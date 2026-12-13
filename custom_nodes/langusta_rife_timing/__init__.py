import math


class LangustaRifeTiming:
    """Preserve exact source video duration and the original audio timebase."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "original_images": ("IMAGE",),
            "fps": ("FLOAT", {"forceInput": True}),
            "multiplier": ("INT", {"default": 2, "min": 2, "max": 4}),
        }}

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "apply"
    CATEGORY = "Langusta/video"

    def apply(self, images, original_images, fps, multiplier):
        import torch
        n = len(original_images)
        if n < 2 or multiplier not in (2, 3, 4) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid RIFE timing inputs")
        if len(images) != (n - 1) * multiplier + 1:
            raise ValueError("Unexpected RIFE frame count; cannot preserve duration safely")
        tail = images[-1:].expand(multiplier - 1, *images.shape[1:])
        return (torch.cat((images, tail), dim=0), float(fps) * multiplier)


def upscale_dimensions(width, height, target):
    """Fit actual source aspect ratio into an oriented resolution preset."""
    presets = {"1080p": (1920, 1080), "2K": (2560, 1440), "4K": (3840, 2160)}
    if width <= 0 or height <= 0 or target not in presets:
        raise ValueError("Invalid Director upscale dimensions or target")
    limit_w, limit_h = presets[target]
    if width < height:
        limit_w, limit_h = limit_h, limit_w
    elif width == height:
        limit_w = limit_h
    scale = min(limit_w / width, limit_h / height)
    # Even dimensions are safe for video chroma subsampling; rounding changes
    # the source aspect ratio by at most one pixel per dimension.
    out_w = min(limit_w, max(2, 2 * round(width * scale / 2)))
    out_h = min(limit_h, max(2, 2 * round(height * scale / 2)))
    if min(out_w, out_h) < 256:
        raise ValueError("Director upscale target is outside the TensorRT custom size range")
    return out_w, out_h


class LangustaUpscaleSize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "target": (["1080p", "2K", "4K"],),
        }}

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")
    FUNCTION = "apply"
    CATEGORY = "Langusta/video"

    def apply(self, images, target):
        # ComfyUI IMAGE tensors use BHWC layout.
        if len(images.shape) != 4:
            raise ValueError("Expected BHWC image batch")
        _, height, width, _ = images.shape
        out_w, out_h = upscale_dimensions(width, height, target)
        print(f"[langusta] Upscale {width}x{height} -> {out_w}x{out_h} ({target}, aspect preserved)", flush=True)
        return out_w, out_h


NODE_CLASS_MAPPINGS = {
    "LangustaRifeTiming": LangustaRifeTiming,
    "LangustaUpscaleSize": LangustaUpscaleSize,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LangustaRifeTiming": "Langusta RIFE Timing",
    "LangustaUpscaleSize": "Langusta Aspect-Preserving Upscale Size",
}
