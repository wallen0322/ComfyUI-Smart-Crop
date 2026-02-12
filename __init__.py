from .smart_crop import SmartCrop

NODE_CLASS_MAPPINGS = {
    "SmartCrop": SmartCrop
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SmartCrop": "Smart Crop Img"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
