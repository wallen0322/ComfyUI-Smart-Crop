# ComfyUI Smart Crop (智能裁切节点)

A ComfyUI custom node for intelligent image cropping with aspect ratio support, face detection, and saliency detection. Supports splitting images into grids (2x2, 3x3, etc.) before cropping.

这是一个 ComfyUI 自定义节点，用于智能图片裁剪。支持多种长宽比、人脸检测、显著区域检测。支持先将图片按网格（如 2x2, 3x3）拆分后再进行裁剪。

## Features (功能)

*   **Grid Splitting (宫格拆分)**: Split image into `1x1`, `2x2`, `3x3` tiles. Output assumes a batch of cropped images.
    *   支持 `1x1 (不切分)`, `2x2 (4宫格)`, `3x3 (9宫格)` 等。输出为裁剪后的图片批次。
*   **Target Ratio (目标比例)**: Preset ratios `1:1`, `16:9`, `4:3`, `3:2`, `2:3`, `3:4`, `9:16`, `21:9`, `9:21`.
    *   预设多种常见比例。
*   **Smart Detection (智能检测)**:
    *   `Center (居中)`: Standard center crop. (标准居中裁剪)
    *   `Face (人脸优先)`: Detects faces using OpenCV and centers crop on them. (使用 OpenCV 检测人脸并居中)
    *   `Saliency (显著区域)`: Detects salient objects and centers crop. (检测画面显著区域并居中)
*   **Padding (边缘留白)**: Adjustable padding to shrink the crop box. (可调整边缘留白)

## Installation (安装)

1.  Clone this repository into your `ComfyUI/custom_nodes/` directory:
    ```bash
    cd ComfyUI/custom_nodes/
    git clone https://github.com/wallen0322/ComfyUI-Smart-Crop.git
    ```
2.  Install dependencies (usually pre-installed in ComfyUI environments):
    ```bash
    pip install opencv-python numpy torch
    ```
3.  Restart ComfyUI.

## Usage (使用)

1.  Add the node **Smart Crop Img**.
2.  Connect an image.
3.  Select desired **宫格样式 (Grid Style)**, **目标比例 (Ratio)**, and **裁剪模式 (Mode)**.
