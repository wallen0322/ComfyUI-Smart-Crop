import torch
import numpy as np
import cv2
import os

class SmartCrop:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "宫格样式": (["1x1 (不切分)", "2x2 (4宫格)", "3x3 (9宫格)", "4x4 (16宫格)", "5x5 (25宫格)"],),
                "目标比例": (["1:1", "16:9", "4:3", "3:2", "2:3", "3:4", "9:16", "21:9", "9:21"],),
                "裁剪模式": (["居中 (Center)", "人脸优先 (Face)", "显著区域 (Saliency)"],),
                "边缘留白": ("INT", {"default": 0, "min": 0, "max": 1024}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "INT", "MASK")
    RETURN_NAMES = ("cropped_image", "crop_x", "crop_y", "crop_w", "crop_h", "crop_mask")
    FUNCTION = "crop"
    CATEGORY = "image/processing"

    def parse_aspect_ratio(self, aspect_ratio):
        try:
            raw = str(aspect_ratio).strip()
            if ":" in raw:
                w, h = map(float, raw.split(":"))
                if w > 0 and h > 0:
                    return w, h
            val = float(raw)
            if val > 0:
                return val, 1.0
        except:
            pass
        return 1.0, 1.0

    def get_crop_rect(self, width, height, aspect_ratio_str):
        rw, rh = self.parse_aspect_ratio(aspect_ratio_str)
        target_ratio = rw / rh
        source_ratio = width / height

        if abs(source_ratio - target_ratio) < 0.01:
            return 0, 0, width, height

        if source_ratio > target_ratio:
            # Source is wider than target: Crop width
            new_w = int(height * target_ratio)
            start_x = (width - new_w) // 2
            return start_x, 0, new_w, height
        else:
            # Source is taller than target: Crop height
            new_h = int(width / target_ratio)
            start_y = (height - new_h) // 2
            return 0, start_y, width, new_h

    def detect_face(self, img_np):
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        # Check standard paths if cv2.data is missing or broken
        if not os.path.exists(cascade_path):
             pass 
             
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None
        
        center_x = 0
        center_y = 0
        total_area = 0
        
        for (x, y, w, h) in faces:
            area = w * h
            center_x += (x + w / 2) * area
            center_y += (y + h / 2) * area
            total_area += area
            
        if total_area > 0:
            return (int(center_x / total_area), int(center_y / total_area))
        return None

    def detect_saliency(self, img_np):
        try:
            h, w = img_np.shape[:2]
            small_w = 64
            small_h = int(h * (small_w / w)) if w > 0 else 64
            if small_h <= 0: small_h = 64
            
            small = cv2.resize(img_np, (small_w, small_h))
            gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            
            img_dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
            magnitude = cv2.magnitude(img_dft[:,:,0], img_dft[:,:,1])
            log_amplitude = np.log(magnitude + 1.0)
            avg_log_amplitude = cv2.blur(log_amplitude, (3, 3))
            spectral_residual = log_amplitude - avg_log_amplitude
            
            sin_spectrum = np.sin(spectral_residual)
            cos_spectrum = np.cos(spectral_residual)
            
            img_dft_back = np.zeros_like(img_dft)
            img_dft_back[:,:,0] = np.exp(log_amplitude) * cos_spectrum
            img_dft_back[:,:,1] = np.exp(log_amplitude) * sin_spectrum
            
            img_back = cv2.idft(img_dft_back)
            img_back = cv2.magnitude(img_back[:,:,0], img_back[:,:,1])
            
            cv2.normalize(img_back, img_back, 0, 1, cv2.NORM_MINMAX)
            saliency_map = cv2.resize(img_back, (w, h))
            saliency_map = (saliency_map * 255).astype(np.uint8)
            
            M = cv2.moments(saliency_map, binaryImage=False)
            if M["m00"] > 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                return (cX, cY)
        except Exception:
            pass
        return None

    def crop(self, image, 宫格样式, 目标比例, 裁剪模式, 边缘留白):
        # inputs are now Chinese keys
        # We need to map them back to logic
        
        # Grid Style: "2x2 (4宫格)"
        rows, cols = 1, 1
        if "x" in 宫格样式:
            try:
                # "2x2 (4宫格)" -> "2x2"
                pure = 宫格样式.split(" ")[0]
                if "x" in pure:
                    parts = pure.split("x")
                    cols = int(parts[0])
                    rows = int(parts[1])
            except:
                rows, cols = 1, 1

        # Mode: "居中 (Center)", "人脸优先 (Face)", "显著区域 (Saliency)"
        mode_key = "center"
        if "Face" in 裁剪模式 or "人脸" in 裁剪模式:
            mode_key = "face"
        elif "Saliency" in 裁剪模式 or "显著" in 裁剪模式:
            mode_key = "saliency"
        
        target_ratio = 目标比例
        padding = 边缘留白

        results = []
        masks = []
        all_x = []
        all_y = []
        all_w = []
        all_h = []
        
        for i in range(image.shape[0]):
            img_tensor = image[i]
            H, W = img_tensor.shape[:2]
            
            row_h = H // rows
            col_w = W // cols
            
            for r in range(rows):
                for c in range(cols):
                    tile_y = r * row_h
                    tile_x = c * col_w
                    
                    current_h = row_h
                    current_w = col_w
                    if r == rows - 1: current_h = H - tile_y
                    if c == cols - 1: current_w = W - tile_x
                    
                    tile_tensor = img_tensor[tile_y:tile_y+current_h, tile_x:tile_x+current_w, :]
                    tile_np = (tile_tensor.cpu().numpy() * 255).astype(np.uint8)
                    
                    # Base Crop
                    base_cx, base_cy, cw, ch = self.get_crop_rect(current_w, current_h, target_ratio)
                    
                    # Apply Padding (shrink crop box)
                    if padding > 0:
                        # Ensure we don't shrink to zero
                        cw = max(1, cw - 2 * padding)
                        ch = max(1, ch - 2 * padding)
                        # Re-calculate Base TopLeft to center the smaller box in the tile (effectively adding margin)
                        base_cx = (current_w - cw) // 2
                        base_cy = (current_h - ch) // 2
                    
                    center_cx = base_cx + cw / 2
                    center_cy = base_cy + ch / 2
                    
                    detection_center = None
                    if mode_key == "face":
                        detection_center = self.detect_face(tile_np)
                    elif mode_key == "saliency":
                        detection_center = self.detect_saliency(tile_np)
                    
                    shift_tx = 0
                    shift_ty = 0
                    
                    if detection_center:
                        tx, ty = detection_center
                        shift_tx = tx - center_cx
                        shift_ty = ty - center_cy
                    
                    final_tx = base_cx + shift_tx
                    final_ty = base_cy + shift_ty
                    
                    # Clamp
                    if final_tx < 0: final_tx = 0
                    if final_ty < 0: final_ty = 0
                    # if shift pushes box out of right/bottom, pull it back
                    if final_tx + cw > current_w: final_tx = current_w - cw
                    if final_ty + ch > current_h: final_ty = current_h - ch
                    
                    final_tx = max(0, int(final_tx))
                    final_ty = max(0, int(final_ty))
                    final_cw = int(min(cw, current_w - final_tx))
                    final_ch = int(min(ch, current_h - final_ty))
                    
                    cropped_tile = tile_tensor[final_ty:final_ty+final_ch, final_tx:final_tx+final_cw, :]
                    results.append(cropped_tile)
                    
                    global_x = tile_x + final_tx
                    global_y = tile_y + final_ty
                    
                    all_x.append(global_x)
                    all_y.append(global_y)
                    all_w.append(final_cw)
                    all_h.append(final_ch)
                    
                    mask = torch.zeros((H, W), dtype=torch.float32, device=image.device)
                    mask[global_y:global_y+final_ch, global_x:global_x+final_cw] = 1.0
                    masks.append(mask)

        if not results:
             return (image, 0, 0, image.shape[2], image.shape[1], torch.zeros((image.shape[1], image.shape[2])))

        try:
             final_img = torch.stack(results)
             final_mask = torch.stack(masks)
        except RuntimeError:
             target_h, target_w = results[0].shape[:2]
             resized_results = []
             for res in results:
                 res_p = res.permute(2, 0, 1).unsqueeze(0)
                 res_r = torch.nn.functional.interpolate(res_p, size=(target_h, target_w), mode="bilinear", align_corners=False)
                 res_back = res_r.squeeze(0).permute(1, 2, 0)
                 resized_results.append(res_back)
             final_img = torch.stack(resized_results)
             final_mask = torch.stack(masks)

        return (final_img, all_x[0], all_y[0], all_w[0], all_h[0], final_mask)
