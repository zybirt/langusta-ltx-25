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


NODE_CLASS_MAPPINGS = {"LangustaRifeTiming": LangustaRifeTiming}
NODE_DISPLAY_NAME_MAPPINGS = {"LangustaRifeTiming": "Langusta RIFE Timing"}
