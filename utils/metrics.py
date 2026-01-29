"""
Evaluation Metrics for Image Segmentation

This module implements IoU (Intersection over Union) and Dice Score
metrics for evaluating segmentation models.
"""

import torch
import numpy as np


def calculate_iou(pred, target, threshold=0.5, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU / Jaccard Index).
    
    IoU = |X ∩ Y| / |X ∪ Y|
    
    Args:
        pred (Tensor): Predicted probabilities or logits (B, 1, H, W)
        target (Tensor): Ground truth masks (B, 1, H, W)
        threshold (float): Threshold for binarizing predictions
        smooth (float): Smoothing factor to avoid division by zero
    
    Returns:
        float: IoU score
    """
    # Apply sigmoid if logits
    if pred.min() < 0 or pred.max() > 1:
        pred = torch.sigmoid(pred)
    
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    # Flatten tensors
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    # Calculate intersection and union
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    # Calculate IoU
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def calculate_dice(pred, target, threshold=0.5, smooth=1e-6):
    """
    Calculate Dice Score (F1 Score for segmentation).
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    
    Args:
        pred (Tensor): Predicted probabilities or logits (B, 1, H, W)
        target (Tensor): Ground truth masks (B, 1, H, W)
        threshold (float): Threshold for binarizing predictions
        smooth (float): Smoothing factor to avoid division by zero
    
    Returns:
        float: Dice score
    """
    # Apply sigmoid if logits
    if pred.min() < 0 or pred.max() > 1:
        pred = torch.sigmoid(pred)
    
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    # Flatten tensors
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    # Calculate intersection
    intersection = (pred_flat * target_flat).sum()
    
    # Calculate Dice
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    return dice.item()


def calculate_pixel_accuracy(pred, target, threshold=0.5):
    """
    Calculate Pixel Accuracy.
    
    Accuracy = (TP + TN) / (TP + TN + FP + FN)
    
    Args:
        pred (Tensor): Predicted probabilities or logits (B, 1, H, W)
        target (Tensor): Ground truth masks (B, 1, H, W)
        threshold (float): Threshold for binarizing predictions
    
    Returns:
        float: Pixel accuracy
    """
    # Apply sigmoid if logits
    if pred.min() < 0 or pred.max() > 1:
        pred = torch.sigmoid(pred)
    
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    # Calculate accuracy
    correct = (pred_binary == target).float().sum()
    total = target.numel()
    
    return (correct / total).item()


class MetricTracker:
    """
    Tracks and computes running averages of metrics during training/validation.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.iou_sum = 0.0
        self.dice_sum = 0.0
        self.accuracy_sum = 0.0
        self.count = 0
    
    def update(self, pred, target, threshold=0.5):
        """
        Update metrics with new batch.
        
        Args:
            pred (Tensor): Predicted logits
            target (Tensor): Ground truth masks
            threshold (float): Threshold for binarization
        """
        self.iou_sum += calculate_iou(pred, target, threshold)
        self.dice_sum += calculate_dice(pred, target, threshold)
        self.accuracy_sum += calculate_pixel_accuracy(pred, target, threshold)
        self.count += 1
    
    def get_metrics(self):
        """
        Get average metrics.
        
        Returns:
            dict: Dictionary with average IoU, Dice, and Accuracy
        """
        if self.count == 0:
            return {'iou': 0.0, 'dice': 0.0, 'accuracy': 0.0}
        
        return {
            'iou': self.iou_sum / self.count,
            'dice': self.dice_sum / self.count,
            'accuracy': self.accuracy_sum / self.count
        }


if __name__ == '__main__':
    # Test metrics
    pred = torch.randn(2, 1, 128, 128)
    target = torch.randint(0, 2, (2, 1, 128, 128)).float()
    
    iou = calculate_iou(pred, target)
    dice = calculate_dice(pred, target)
    accuracy = calculate_pixel_accuracy(pred, target)
    
    print(f"IoU: {iou:.4f}")
    print(f"Dice: {dice:.4f}")
    print(f"Pixel Accuracy: {accuracy:.4f}")
    
    # Test MetricTracker
    tracker = MetricTracker()
    for _ in range(5):
        pred = torch.randn(2, 1, 128, 128)
        target = torch.randint(0, 2, (2, 1, 128, 128)).float()
        tracker.update(pred, target)
    
    metrics = tracker.get_metrics()
    print(f"\nAverage metrics over 5 batches:")
    print(f"IoU: {metrics['iou']:.4f}")
    print(f"Dice: {metrics['dice']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
