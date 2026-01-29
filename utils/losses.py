"""
Loss Functions for Image Segmentation

This module implements BCE and Dice loss functions for training
segmentation models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    Dice Loss = 1 - Dice
    """
    
    def __init__(self, smooth=1e-6):
        """
        Args:
            smooth (float): Smoothing factor to avoid division by zero
        """
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Calculate Dice Loss.
        
        Args:
            pred (Tensor): Predicted logits (B, 1, H, W)
            target (Tensor): Ground truth masks (B, 1, H, W)
        
        Returns:
            Tensor: Dice loss value
        """
        # Apply sigmoid to get probabilities
        pred = torch.sigmoid(pred)
        
        # Flatten tensors
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Calculate intersection and union
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        # Calculate Dice score
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice Loss for segmentation.
    
    Loss = BCE + alpha * Dice_Loss
    """
    
    def __init__(self, alpha=1.0, smooth=1e-6):
        """
        Args:
            alpha (float): Weight for Dice loss component
            smooth (float): Smoothing factor for Dice loss
        """
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)
    
    def forward(self, pred, target):
        """
        Calculate combined loss.
        
        Args:
            pred (Tensor): Predicted logits (B, 1, H, W)
            target (Tensor): Ground truth masks (B, 1, H, W)
        
        Returns:
            Tensor: Combined loss value
        """
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        
        return bce_loss + self.alpha * dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL = -alpha * (1 - p)^gamma * log(p)
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        """
        Args:
            alpha (float): Weighting factor for positive class
            gamma (float): Focusing parameter
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Calculate Focal Loss.
        
        Args:
            pred (Tensor): Predicted logits (B, 1, H, W)
            target (Tensor): Ground truth masks (B, 1, H, W)
        
        Returns:
            Tensor: Focal loss value
        """
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pred_prob = torch.sigmoid(pred)
        
        # Calculate focal weight
        p_t = target * pred_prob + (1 - target) * (1 - pred_prob)
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply alpha weighting
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)
        
        focal_loss = alpha_weight * focal_weight * bce
        
        return focal_loss.mean()


if __name__ == '__main__':
    # Test loss functions
    pred = torch.randn(2, 1, 128, 128)
    target = torch.randint(0, 2, (2, 1, 128, 128)).float()
    
    dice_loss = DiceLoss()
    combined_loss = CombinedLoss()
    focal_loss = FocalLoss()
    
    print(f"Dice Loss: {dice_loss(pred, target):.4f}")
    print(f"Combined Loss: {combined_loss(pred, target):.4f}")
    print(f"Focal Loss: {focal_loss(pred, target):.4f}")
