"""
Oxford-IIIT Pets Dataset Loader

This module provides data loading utilities for the Oxford-IIIT Pets dataset,
including preprocessing and train/validation splitting.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from PIL import Image
import numpy as np


class PetsSegmentationDataset(Dataset):
    """
    Custom Dataset wrapper for Oxford-IIIT Pets segmentation.
    
    Converts the trimap masks to binary masks:
    - Foreground (pet): 1
    - Background: 0
    - Border pixels: treated as foreground
    """
    
    def __init__(self, root, split='trainval', transform=None, target_transform=None, download=True):
        """
        Args:
            root (str): Root directory of the dataset
            split (str): 'trainval' or 'test'
            transform: Transformations for the input image
            target_transform: Transformations for the mask
            download (bool): Download the dataset if not found
        """
        self.dataset = OxfordIIITPet(
            root=root,
            split=split,
            target_types='segmentation',
            download=download
        )
        self.transform = transform
        self.target_transform = target_transform
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, mask = self.dataset[idx]
        
        # Convert PIL images to numpy for processing
        image = np.array(image)
        mask = np.array(mask)
        
        # Convert trimap to binary mask
        # Original values: 1=foreground, 2=background, 3=border
        # Convert to: 1=pet (foreground + border), 0=background
        binary_mask = np.where(mask == 2, 0, 1).astype(np.float32)
        
        # Apply transforms
        if self.transform is not None:
            transformed = self.transform(image=image, mask=binary_mask)
            image = transformed['image']
            binary_mask = transformed['mask']
        
        # Ensure mask has channel dimension
        if isinstance(binary_mask, np.ndarray):
            binary_mask = torch.from_numpy(binary_mask).unsqueeze(0)
        elif len(binary_mask.shape) == 2:
            binary_mask = binary_mask.unsqueeze(0)
        
        return image, binary_mask


def get_dataloaders(root='./data', batch_size=16, num_workers=4, 
                    train_transform=None, val_transform=None,
                    val_split=0.2, seed=42):
    """
    Create train and validation dataloaders for Oxford-IIIT Pets dataset.
    
    Args:
        root (str): Root directory for dataset
        batch_size (int): Batch size for dataloaders
        num_workers (int): Number of workers for data loading
        train_transform: Albumentations transform for training
        val_transform: Albumentations transform for validation
        val_split (float): Fraction of data to use for validation
        seed (int): Random seed for reproducibility
    
    Returns:
        tuple: (train_loader, val_loader)
    """
    # Create full training dataset
    full_dataset = PetsSegmentationDataset(
        root=root,
        split='trainval',
        transform=None,
        download=True
    )
    
    # Calculate split sizes
    total_size = len(full_dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size
    
    # Split dataset
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(total_size), 
        [train_size, val_size],
        generator=generator
    )
    
    # Create separate datasets with appropriate transforms
    train_dataset = SubsetDataset(full_dataset, list(train_indices), train_transform)
    val_dataset = SubsetDataset(full_dataset, list(val_indices), val_transform)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Dataset loaded: {train_size} train, {val_size} val samples")
    
    return train_loader, val_loader


class SubsetDataset(Dataset):
    """Subset of a dataset with custom transforms."""
    
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image, mask = self.dataset.dataset[real_idx]
        
        # Convert to numpy
        image = np.array(image)
        mask = np.array(mask)
        
        # Convert trimap to binary mask
        binary_mask = np.where(mask == 2, 0, 1).astype(np.float32)
        
        # Apply transforms
        if self.transform is not None:
            transformed = self.transform(image=image, mask=binary_mask)
            image = transformed['image']
            binary_mask = transformed['mask']
        
        # Ensure mask has channel dimension
        if isinstance(binary_mask, np.ndarray):
            binary_mask = torch.from_numpy(binary_mask).unsqueeze(0)
        elif len(binary_mask.shape) == 2:
            binary_mask = binary_mask.unsqueeze(0)
            
        return image, binary_mask


if __name__ == '__main__':
    # Test dataset loading
    from augmentations import get_train_transforms, get_val_transforms
    
    train_loader, val_loader = get_dataloaders(
        root='./data',
        batch_size=4,
        train_transform=get_train_transforms(),
        val_transform=get_val_transforms()
    )
    
    # Get a batch
    images, masks = next(iter(train_loader))
    print(f"Image batch shape: {images.shape}")
    print(f"Mask batch shape: {masks.shape}")
    print(f"Image range: [{images.min():.2f}, {images.max():.2f}]")
    print(f"Mask unique values: {torch.unique(masks)}")
