"""
Data Augmentation Pipelines

This module provides augmentation transforms for training and validation
using the Albumentations library.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size=128):
    """
    Get training augmentation pipeline.
    
    Includes:
    - Resize to image_size
    - Random horizontal flip
    - Random crop (with padding if needed)
    - Color jittering
    - Normalization (ImageNet mean/std)
    
    Args:
        image_size (int): Target image size
    
    Returns:
        A.Compose: Albumentations transform pipeline
    """
    return A.Compose([
        # Resize first
        A.Resize(height=image_size + 32, width=image_size + 32),
        
        # Random crop
        A.RandomCrop(height=image_size, width=image_size),
        
        # Horizontal flip with 50% probability
        A.HorizontalFlip(p=0.5),
        
        # Slight rotation
        A.Rotate(limit=15, p=0.3),
        
        # Color augmentations (only for image, not mask)
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=1),
        ], p=0.3),
        
        # Normalize with ImageNet statistics
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        
        # Convert to PyTorch tensor
        ToTensorV2()
    ])


def get_val_transforms(image_size=128):
    """
    Get validation/test augmentation pipeline.
    
    Only includes:
    - Resize
    - Normalization
    
    Args:
        image_size (int): Target image size
    
    Returns:
        A.Compose: Albumentations transform pipeline
    """
    return A.Compose([
        # Resize to target size
        A.Resize(height=image_size, width=image_size),
        
        # Normalize with ImageNet statistics
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        
        # Convert to PyTorch tensor
        ToTensorV2()
    ])


def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Denormalize a tensor image for visualization.
    
    Args:
        tensor (Tensor): Normalized image tensor (C, H, W)
        mean (list): Normalization mean
        std (list): Normalization std
    
    Returns:
        Tensor: Denormalized image tensor
    """
    import torch
    
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    
    if tensor.is_cuda:
        mean = mean.cuda()
        std = std.cuda()
    
    return tensor * std + mean


if __name__ == '__main__':
    import numpy as np
    
    # Create dummy image and mask
    image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    mask = np.random.randint(0, 2, (256, 256), dtype=np.float32)
    
    # Test train transforms
    train_transform = get_train_transforms(128)
    result = train_transform(image=image, mask=mask)
    
    print(f"Original image shape: {image.shape}")
    print(f"Original mask shape: {mask.shape}")
    print(f"Transformed image shape: {result['image'].shape}")
    print(f"Transformed mask shape: {result['mask'].shape}")
    print(f"Image dtype: {result['image'].dtype}")
    print(f"Mask dtype: {result['mask'].dtype}")
    
    # Test val transforms
    val_transform = get_val_transforms(128)
    result = val_transform(image=image, mask=mask)
    
    print(f"\nVal transformed image shape: {result['image'].shape}")
    print(f"Val transformed mask shape: {result['mask'].shape}")
