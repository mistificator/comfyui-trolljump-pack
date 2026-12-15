import sys
import time
import torch
import comfy.utils
import comfy.lora
import comfy.model_management


DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def get_direct_param(module: torch.nn.Module, attr_name: str):
    """Returns a direct parameter or tensor attribute from a module without recursing into children."""
    if attr_name in module._parameters:
        return module._parameters[attr_name]
    if attr_name in module.__dict__ and isinstance(module.__dict__[attr_name], torch.Tensor):
        return module.__dict__[attr_name]
    return None


def dequantize_param(
    module: torch.nn.Module,
    param: torch.Tensor,
    compute_device: torch.device,
) -> torch.Tensor:
    """
    Dequantizes ComfyUI QuantizedTensor (mxfp8, nvfp4, asym_w4a8_int8, int8, fp8),
    legacy scaled_fp8, or standard floating-point weights into a dense float32 tensor
    on compute_device without mutating the source model.
    """
    t = param.detach()

    # 1. MixedPrecisionOps / comfy_kitchen QuantizedTensor path
    if hasattr(t, "dequantize") and callable(t.dequantize):
        # Always dequantize BEFORE casting dtype to avoid QuantizedTensor .to(dtype) no-op issues
        dq = None
        try:
            t_dev = t.to(device=compute_device)
            dq = t_dev.dequantize()
        except Exception:
            try:
                dq = t.dequantize()
            except Exception:
                dq = t.to(device="cpu").dequantize()
        return dq.to(device=compute_device, dtype=torch.float32)

    # 2. Legacy scaled_fp8 path (plain float8 weight + module.scale_weight buffer)
    w_f32 = t.to(device=compute_device, dtype=torch.float32)
    scale_w = getattr(module, "scale_weight", None)
    fp8_dtypes = tuple(
        dt for dt in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dt is not None
    )
    if isinstance(scale_w, torch.Tensor) and fp8_dtypes and t.dtype in fp8_dtypes:
        w_f32 = w_f32 * scale_w.detach().to(device=compute_device, dtype=torch.float32)

    return w_f32


def apply_active_patches(
    model_patcher,
    full_key: str,
    weight_f32: torch.Tensor,
) -> torch.Tensor:
    """Applies any pending patches from model_patcher.patches onto an already-dequantized float32 tensor."""
    patches_dict = getattr(model_patcher, "patches", None)
    if not patches_dict or full_key not in patches_dict:
        return weight_f32

    patch_list = patches_dict[full_key]
    if not patch_list:
        return weight_f32

    try:
        # Clone to guarantee we never mutate cached model weights if they were already float32 on GPU
        return comfy.lora.calculate_weight(patch_list, weight_f32.clone(), full_key)
    except Exception as e:
        print(f"\n[Trolljump] Warning: Failed to apply active patches for {full_key}: {e}")
        return weight_f32


def _randomized_subspace_svd(
    matrix: torch.Tensor,
    q: int,
    niter: int,
    seed: int = 42,
):
    """
    Deterministic Halko-Martinsson-Tropp randomized subspace iteration SVD with
    QR re-orthogonalization at every half-step. Always operates along the smaller dimension.
    """
    transposed = matrix.shape[0] < matrix.shape[1]
    A = matrix.t() if transposed else matrix
    _, n_small = A.shape

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    R = torch.randn((n_small, q), dtype=A.dtype, generator=gen).to(device=A.device)

    Y = torch.matmul(A, R)
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    del R, Y

    for _ in range(niter):
        Z = torch.matmul(A.t(), Q)
        Q_z, _ = torch.linalg.qr(Z, mode="reduced")
        del Z
        Y = torch.matmul(A, Q_z)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        del Q_z, Y

    B = torch.matmul(Q.t(), A)
    U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
    U = torch.matmul(Q, U_b)
    del Q, B, U_b

    if transposed:
        return Vh.t(), S, U.t()
    return U, S, Vh


def _gram_eigh_top_svd(
    matrix: torch.Tensor,
    q: int,
):
    """
    Exact top-q SVD via symmetric eigendecomposition of the smaller Gram matrix (A^T A or A A^T),
    followed by a thin exact SVD of the projected matrix (A @ V_q) to eliminate squared-spectrum
    precision loss on singular values and left singular vectors.
    """
    transposed = matrix.shape[0] < matrix.shape[1]
    A = matrix.t() if transposed else matrix

    # Normalize before forming Gram matrix to prevent float32 overflow/underflow
    scale = A.abs().max().clamp_min(1e-12)
    A_scaled = A / scale
    G = torch.matmul(A_scaled.t(), A_scaled)
    del A_scaled

    _, evecs = torch.linalg.eigh(G)
    del G

    # eigh returns eigenvalues in ascending order; take top-q eigenvectors in descending order
    V_q = evecs[:, -q:].flip(1).contiguous()
    del evecs

    # Project original unscaled A onto V_q and compute tiny exact thin SVD
    Y = torch.matmul(A, V_q)
    U_y, S, Vh_y = torch.linalg.svd(Y, full_matrices=False)
    del Y

    Vh = torch.matmul(Vh_y, V_q.t())
    del Vh_y, V_q

    if transposed:
        return Vh.t(), S, U_y.t()
    return U_y, S, Vh


class Model_Subtract_LoRA:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_target": ("MODEL",),
                "model_base": ("MODEL",),
                "rank_mode": (
                    ["fixed", "optimal", "energy_99", "energy_95"],
                    {"default": "fixed"},
                ),
                "rank": ("INT", {"default": 32, "min": 1, "max": 512, "step": 1}),
                "multiplier": (
                    "FLOAT",
                    {"default": 1.0, "min": -5.0, "max": 5.0, "step": 0.05},
                ),
                "svd_mode": (
                    ["fast_lowrank", "medium_subspace", "high_gram_eigh", "exact_full"],
                    {"default": "medium_subspace"},
                ),
                "output_dtype": (["bf16", "fp16", "fp32"], {"default": "bf16"}),
                "include_1d_diff": ("BOOLEAN", {"default": True}),
                "min_diff_threshold": (
                    "FLOAT",
                    {
                        "default": 1e-6,
                        "min": 0.0,
                        "max": 1e-2,
                        "step": 1e-6,
                        "round": 0.000001,
                    },
                ),
            }
        }

    RETURN_TYPES = ("LORA_MODEL",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "extract_lora"
    CATEGORY = "advanced/loaders/Trolljump"

    def _collect_diffusion_modules(self, model_patcher) -> dict:
        """Collects diffusion_model submodules by full name, bypassing state_dict synthetic keys."""
        root = model_patcher.model
        has_diff_prefix = hasattr(root, "diffusion_model")
        modules = {}
        for name, mod in root.named_modules():
            if not name:
                continue
            if has_diff_prefix and not (
                name == "diffusion_model" or name.startswith("diffusion_model.")
            ):
                continue
            modules[name] = mod
        return modules

    def _select_rank(
        self,
        S: torch.Tensor,
        total_energy: torch.Tensor,
        rank_mode: str,
        target_rank: int,
        max_possible_rank: int,
    ) -> int:
        """Determines the output rank according to the selected mode."""
        if rank_mode == "fixed":
            r = min(target_rank, max_possible_rank)
        elif rank_mode == "optimal":
            threshold = S[0] * 0.01
            r = int((S > threshold).sum().item())
            r = min(r, target_rank, max_possible_rank)
        elif rank_mode in ("energy_99", "energy_95"):
            target_ratio = 0.99 if rank_mode == "energy_99" else 0.95
            cum_energy = torch.cumsum(S * S, dim=0) / total_energy.clamp_min(1e-12)
            above = torch.nonzero(cum_energy >= target_ratio, as_tuple=False)
            if above.numel() > 0:
                r = int(above[0].item()) + 1
            else:
                r = int(S.numel())
            r = min(r, target_rank, max_possible_rank)
        else:
            r = min(target_rank, max_possible_rank)

        return max(1, min(r, int(S.numel())))

    def _compute_svd(
        self,
        matrix: torch.Tensor,
        svd_mode: str,
        rank_mode: str,
        target_rank: int,
        compute_device: torch.device,
    ):
        """Runs fast, medium subspace, high Gram-eigh, or exact full SVD with seamless CPU fallback."""
        min_dim = min(matrix.shape[0], matrix.shape[1])

        def _dispatch(mat: torch.Tensor):
            if svd_mode == "exact_full" or min_dim <= 256:
                return torch.linalg.svd(mat, full_matrices=False)

            if svd_mode == "high_gram_eigh":
                q = min(target_rank + 16, min_dim)
                return _gram_eigh_top_svd(mat, q=q)

            if svd_mode == "medium_subspace":
                oversample = min(128, max(64, target_rank))
                q = min(target_rank + oversample, min_dim)
                if q >= min_dim:
                    return _gram_eigh_top_svd(mat, q=min_dim)
                return _randomized_subspace_svd(mat, q=q, niter=12, seed=42)

            # fast_lowrank
            oversample = 16 if rank_mode != "fixed" else 8
            q = min(target_rank + oversample, min_dim)
            if q >= min_dim:
                return torch.linalg.svd(mat, full_matrices=False)
            return _randomized_subspace_svd(mat, q=q, niter=4, seed=42)

        try:
            return _dispatch(matrix)
        except RuntimeError:
            # Fallback to CPU on CUDA cuSOLVER error or transient OOM
            if compute_device.type == "cuda":
                torch.cuda.empty_cache()
            mat_cpu = matrix.to(device="cpu")
            return _dispatch(mat_cpu)

    def extract_lora(
        self,
        model_target,
        model_base,
        rank_mode,
        rank,
        multiplier,
        svd_mode,
        output_dtype,
        include_1d_diff,
        min_diff_threshold,
    ):
        if abs(multiplier) < 1e-8:
            print("[Trolljump] Multiplier is zero. Returning empty LORA_MODEL.")
            return ({},)

        compute_device = comfy.model_management.get_torch_device()
        offload_device = torch.device("cpu")
        out_dtype = DTYPE_MAP.get(output_dtype, torch.bfloat16)

        comfy.model_management.soft_empty_cache()

        target_modules = self._collect_diffusion_modules(model_target)
        base_modules = self._collect_diffusion_modules(model_base)

        param_pairs = []
        missing_count = 0
        shape_mismatch_count = 0

        for mod_name, mod_t in target_modules.items():
            mod_b = base_modules.get(mod_name)
            if mod_b is None:
                missing_count += 1
                continue

            for attr_name in ("weight", "bias"):
                p_t = get_direct_param(mod_t, attr_name)
                p_b = get_direct_param(mod_b, attr_name)
                if p_t is None or p_b is None:
                    continue
                if not include_1d_diff and attr_name == "bias":
                    continue
                param_pairs.append((mod_name, attr_name, mod_t, mod_b, p_t, p_b))

        total_params = len(param_pairs)
        if total_params == 0:
            print("[Trolljump] No matching parameters found between target and base models.")
            return ({},)

        print(
            f"[Trolljump] Subtracting {total_params} parameters "
            f"(mode={rank_mode}, rank={rank}, svd={svd_mode}, device={compute_device})..."
        )

        pbar = comfy.utils.ProgressBar(total_params)
        lora_out = {}

        extracted_2d = 0
        extracted_1d = 0
        skipped_zero = 0
        failed_count = 0
        t_start = time.perf_counter()

        with torch.no_grad():
            for idx, (mod_name, attr_name, mod_t, mod_b, p_t, p_b) in enumerate(param_pairs):
                comfy.model_management.throw_exception_if_processing_interrupted()

                full_key = f"{mod_name}.{attr_name}"

                try:
                    w_t = dequantize_param(mod_t, p_t, compute_device)
                    w_b = dequantize_param(mod_b, p_b, compute_device)

                    w_t = apply_active_patches(model_target, full_key, w_t)
                    w_b = apply_active_patches(model_base, full_key, w_b)

                    if w_t.shape != w_b.shape:
                        shape_mismatch_count += 1
                        del w_t, w_b
                        pbar.update(1)
                        continue

                    delta_w = (w_t - w_b) * multiplier
                    del w_t, w_b

                    max_abs = delta_w.abs().max().item()
                    if max_abs <= min_diff_threshold or not torch.isfinite(delta_w).all():
                        skipped_zero += 1
                        del delta_w
                        pbar.update(1)
                        continue

                    # Handle 1D parameters (biases and norm weights)
                    if delta_w.ndim == 1:
                        if include_1d_diff:
                            diff_key = (
                                f"{mod_name}.diff_b"
                                if attr_name == "bias"
                                else f"{mod_name}.diff"
                            )
                            lora_out[diff_key] = (
                                delta_w.to(device=offload_device, dtype=out_dtype).contiguous()
                            )
                            extracted_1d += 1
                        else:
                            skipped_zero += 1
                        del delta_w
                        pbar.update(1)
                        continue

                    # Handle 2D+ parameters (Linear / Conv) via SVD
                    out_dim = delta_w.shape[0]
                    in_dim_flat = delta_w.numel() // out_dim
                    matrix = delta_w.reshape(out_dim, in_dim_flat)
                    max_possible_rank = min(out_dim, in_dim_flat)
                    total_energy = (matrix * matrix).sum()

                    U, S, Vh = self._compute_svd(
                        matrix, svd_mode, rank_mode, rank, compute_device
                    )

                    if S.numel() == 0 or S[0].item() <= 1e-12:
                        skipped_zero += 1
                        del delta_w, matrix, U, S, Vh
                        pbar.update(1)
                        continue

                    # Keep energy scalar on same device as S (in case of CPU fallback)
                    r = self._select_rank(
                        S,
                        total_energy.to(device=S.device),
                        rank_mode,
                        rank,
                        max_possible_rank,
                    )

                    U_r = U[:, :r]
                    S_r = S[:r]
                    Vh_r = Vh[:r, :]

                    sqrt_S = torch.sqrt(S_r)
                    up = U_r * sqrt_S.unsqueeze(0)
                    down = sqrt_S.unsqueeze(1) * Vh_r

                    if delta_w.ndim > 2:
                        up = up.reshape(out_dim, r, *([1] * (delta_w.ndim - 2)))
                        down = down.reshape(r, delta_w.shape[1], *delta_w.shape[2:])

                    lora_out[f"{mod_name}.lora_up.weight"] = (
                        up.to(device=offload_device, dtype=out_dtype).contiguous()
                    )
                    lora_out[f"{mod_name}.lora_down.weight"] = (
                        down.to(device=offload_device, dtype=out_dtype).contiguous()
                    )
                    lora_out[f"{mod_name}.alpha"] = torch.tensor(
                        float(r), dtype=out_dtype, device=offload_device
                    )

                    extracted_2d += 1
                    del delta_w, matrix, U, S, Vh, U_r, S_r, Vh_r, sqrt_S, up, down

                except Exception as e:
                    print(f"\n[Trolljump] Error extracting {full_key}: {e}")
                    failed_count += 1

                pbar.update(1)

                done = idx + 1
                if done == 1 or done % max(1, total_params // 25) == 0 or done == total_params:
                    elapsed = time.perf_counter() - t_start
                    eta = (elapsed / done) * (total_params - done)
                    pct = int(done / total_params * 100)
                    bar = ("=" * (pct // 5)).ljust(20)
                    sys.stdout.write(
                        f"\r[Trolljump] Subtract ({svd_mode}): [{bar}] {pct:3d}% "
                        f"({done}/{total_params}) | {elapsed:.1f}s | ETA {eta:.0f}s   "
                    )
                    sys.stdout.flush()

        comfy.model_management.soft_empty_cache()
        total_time = time.perf_counter() - t_start

        print(
            f"\n[Trolljump] Model Subtract LoRA complete in {total_time:.1f}s ({svd_mode}): "
            f"{extracted_2d} LoRA layers | {extracted_1d} 1D diffs | "
            f"{skipped_zero} skipped (zero/tiny) | {shape_mismatch_count} shape mismatch | "
            f"{missing_count} missing modules | {failed_count} failed."
        )

        return (lora_out,)