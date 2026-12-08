"""
Image preprocessing and Dataset for the AccessBnb classification tasks.
The input table should contain file_name and the configured label columns.
Convert unknown labels to NaN before constructing the Dataset.
"""

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def resize_for_dino(
    image: Image.Image,
    size: int = 256,
    padding_color=(124, 116, 104),
) -> Image.Image:
    """
    Return a square RGB image, preserving the full image and aspect ratio.
    Apply this function to original images.  
    DINOv3 ViT input dimensions should be multiples of its 16-pixel patch size.
    """
    if size <= 0 or size % 16 != 0:
        raise ValueError("size must be a positive multiple of 16, such as 256 or 384")

    image = ImageOps.exif_transpose(image)
    # Composite transparent pixels onto the padding color before converting to RGB.
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (*padding_color, 255))
    image = Image.alpha_composite(background, rgba).convert("RGB")

    # Resize the longer side to the requested size.
    width, height = image.size
    scale = size / max(width, height)
    resized_width = max(1, min(size, round(width * scale)))
    resized_height = max(1, min(size, round(height * scale)))
    image = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)

    # Center the image on a square canvas.
    canvas = Image.new("RGB", (size, size), padding_color)
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    canvas.paste(image, (left, top))
    return canvas


def image_to_tensor(
    path,
    image_size=256,
    padding_color=(124, 116, 104),
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
):
    """
    Load an image and return a normalized tensor with shape [3, H, W].
    Pass preprocessing settings when calling this function. The default
    normalization values match DINOv3 LVD-1689M weights.
    """
    mean = torch.as_tensor(mean, dtype=torch.float32).reshape(3, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32).reshape(3, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("mean and std must be finite RGB values, and std must be positive")
    with Image.open(path) as original:
        image = resize_for_dino(original, image_size, padding_color)
    pixels = np.array(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1)
    return (tensor - mean) / std


class AccessBnbDataset(Dataset):
    def __init__(
        self,
        table,
        paths,
        image_size=256,
        label_columns=("step_free", "grab_bar"),
        padding_color=(124, 116, 104),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ):
        self.table = table.reset_index(drop=True).copy()
        self.paths = paths
        self.image_size = image_size
        self.label_columns = list(label_columns)
        self.padding_color = tuple(padding_color)
        self.mean = torch.as_tensor(mean, dtype=torch.float32).reshape(3, 1, 1).clone()
        self.std = torch.as_tensor(std, dtype=torch.float32).reshape(3, 1, 1).clone()

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        image = image_to_tensor(
            self.paths[row["file_name"]],
            image_size=self.image_size,
            padding_color=self.padding_color,
            mean=self.mean,
            std=self.std,
        )
        values = row[self.label_columns].to_numpy(dtype=np.float32)
        known = np.isfinite(values)
        targets = torch.from_numpy(np.where(known, values, 0.0))
        return image, targets, torch.from_numpy(known), row["file_name"]
