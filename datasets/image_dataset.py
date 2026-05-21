import os
import cv2
import random
import numpy as np
import torch
from torch.utils.data import Dataset

def read_image_as_3ch(path):
    """
    工业级图像读取：
    - 灰度图 -> 复制成3通道
    - RGB图 -> 保持3通道
    - 自动兼容各种情况
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    # -------------------------
    # Case 1: 灰度图 (H, W)
    # -------------------------
    if len(img.shape) == 2:
        img = np.stack([img, img, img], axis=-1)
    # -------------------------
    # Case 2: 带 alpha (H, W, 4)
    # -------------------------
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    # -------------------------
    # Case 3: 正常 RGB/BGR (H, W, 3)
    # -------------------------
    elif img.shape[2] == 3:
        pass
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")
    # OpenCV 默认 BGR → 转 RGB（关键！）
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # 归一化
    img = img.astype(np.float32) / 255.0
    # CHW
    img = np.transpose(img, (2, 0, 1))
    return img


class ImageDataset(Dataset):
    def __init__(self, root_dir, patch_size=256):
        self.root_dir = root_dir
        self.patch_size = patch_size

        self.files = sorted([
            os.path.join(root_dir, x)
            for x in os.listdir(root_dir)
            if x.endswith(("png", "jpg", "jpeg", "bmp"))
        ])

    def __len__(self):
        return len(self.files)

    def random_crop(self, img):
        h, w, _ = img.shape

        if h < self.patch_size or w < self.patch_size:
            img = cv2.resize(img, (self.patch_size, self.patch_size))
            return img

        top = random.randint(0, h - self.patch_size)
        left = random.randint(0, w - self.patch_size)

        return img[
            top:top+self.patch_size,
            left:left+self.patch_size
        ]

    
    def __getitem__(self, idx):
        path = self.files[idx]

        img = read_image_as_3ch(path)

        return torch.from_numpy(img)