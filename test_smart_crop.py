import torch
import numpy as np
import cv2
import sys
import os

# Add current directory to path so we can import smart_crop
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from smart_crop import SmartCrop

def test_smart_crop():
    print("Testing Smart Crop Node...")
    
    # Create a dummy image: 512x512 black image with a white square at (100, 100) of size 50x50
    # Tensor shape: (1, 512, 512, 3)
    img_np = np.zeros((512, 512, 3), dtype=np.float32)
    # Draw a "face" or "salient object" - white rectangle
    img_np[100:150, 100:150, :] = 1.0
    
    # Convert to torch tensor
    img_tensor = torch.from_numpy(img_np).unsqueeze(0)
    
    cropper = SmartCrop()
    
    # Test 1: Center Crop to 1:1 (Should be no change if 512x512 input)
    print("Test 1: 1:1 Center Crop (No Change)")
    # Args: image, 宫格样式, 目标比例, 裁剪模式, 边缘留白
    res, x, y, w, h, mask = cropper.crop(img_tensor, "1x1 (不切分)", "1:1", "居中 (Center)", 0)
    print(f"Result shape: {res.shape}, Box: {x},{y},{w},{h}")
    assert res.shape == (1, 512, 512, 3)
    assert w == 512 and h == 512
    
    # Test 2: 16:9 Crop (Target width > height relative)
    # 512x512 (1:1). Target 16:9 (1.77).
    # Source (1.0) < Target (1.77).
    # Source is taller than target. Crop height.
    # New H = W / Target = 512 / (16/9) = 512 * 9 / 16 = 288.
    print("\nTest 2: 16:9 Center Crop")
    res, x, y, w, h, mask = cropper.crop(img_tensor, "1x1 (不切分)", "16:9", "居中 (Center)", 0)
    print(f"Result shape: {res.shape}, Box: {x},{y},{w},{h}")
    assert h == 288
    assert w == 512
    assert y == (512 - 288) // 2
    
    
    # Test 3: Saliency Crop
    print("\nTest 3: 1:2 Saliency Crop")
    # Using 1:2 ratio (tall strip).
    # Since 1:2 is not in the preset list I defined in INPUT_TYPES (only 21:9 etc), 
    # but the logic allows custom string/float parsing if it enters `crop`.
    # However, INPUT_TYPES restriction in ComfyUI prevents user from entering custom if strictly list.
    # But for this test logic, we pass string directly.
    # Wait, INPUT_TYPES has list: ["1:1", "16:9", ...]. 
    # If I pass "1:2" here, the function still accepts it as argument.
    # But in ComfyUI UI, user can't select it if not in list.
    # Let's test a value THAT IS IN THE LIST or close? 
    # Or just test 9:16 (vertical)?
    # 9:16 is 0.5625. 1:2 is 0.5.
    # Let's stick to 1:2 here to match previous logic logic, as I haven't enforced list validation inside `crop`.
    res, x, y, w, h, mask = cropper.crop(img_tensor, "1x1 (不切分)", "1:2", "显著区域 (Saliency)", 0)
    print(f"Result shape: {res.shape}, Box: {x},{y},{w},{h}")
    print(f"Crop X: {x}")
    assert x < 100 # It should shift left to cover the object

    # Test 4: 2x2 Grid Crop
    print("\nTest 4: 2x2 Grid Crop")
    # 2x2 grid on 512x512 image -> 4 tiles of 256x256.
    # We ask for 1:1 ratio. 
    # Output should be batch of 4 images, each 256x256.
    res, x, y, w, h, mask = cropper.crop(img_tensor, "2x2 (4宫格)", "1:1", "居中 (Center)", 0)
    print(f"Result shape: {res.shape}")
    assert res.shape[0] == 4
    assert res.shape[1] == 256 and res.shape[2] == 256
    
    print("\nTests Passed!")

if __name__ == "__main__":
    try:
        test_smart_crop()
    except Exception as e:
        print(f"Test Failed: {e}")
        import traceback
        traceback.print_exc()
