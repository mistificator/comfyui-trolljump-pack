import math


def _sanitize_for_ui(obj):
    """Recursively converts payload values into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_ui(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_ui(v) for v in obj]
    # Fallback for numpy/torch scalar numbers
    if hasattr(obj, "item"):
        try:
            return _sanitize_for_ui(obj.item())
        except Exception:
            return str(obj)
    return str(obj)


class Heatmap_Viewer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "heatmap": ("HEATMAP_DATA",),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "display_heatmap"
    OUTPUT_NODE = True
    CATEGORY = "advanced/loaders/Trolljump"

    def display_heatmap(self, heatmap):
        if not isinstance(heatmap, dict):
            payload = {
                "version": 1,
                "tool": "unknown",
                "title": "Trolljump Heatmap Viewer",
                "subtitle": "No valid HEATMAP_DATA received.",
                "metric": "Spectral (Max Direction)",
                "metric_key": "spectral",
                "scale_mode": "Percentile (98%)",
                "rows": [],
                "cols": [],
                "cells": [],
                "stats": {},
            }
        else:
            payload = _sanitize_for_ui(heatmap)

        return {"ui": {"heatmap_data": [payload]}}
