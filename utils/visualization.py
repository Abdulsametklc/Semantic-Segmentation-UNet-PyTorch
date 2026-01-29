"""
Visualization Utilities for Segmentation

This module provides functions for visualizing segmentation results,
training curves, and model predictions.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from .augmentations import denormalize


def visualize_predictions(images, masks, predictions, save_path=None, num_samples=5):
    """
    Visualize input images, ground truth masks, and predictions side by side.
    
    Args:
        images (Tensor): Batch of input images (B, 3, H, W)
        masks (Tensor): Batch of ground truth masks (B, 1, H, W)
        predictions (Tensor): Batch of predicted masks (B, 1, H, W)
        save_path (str): Path to save the figure (optional)
        num_samples (int): Number of samples to visualize
    
    Returns:
        matplotlib.figure.Figure: The generated figure
    """
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Denormalize image for visualization
        img = denormalize(images[i].cpu())
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        # Get mask and prediction
        mask = masks[i, 0].cpu().numpy()
        
        # Apply sigmoid and threshold to prediction
        pred = predictions[i, 0]
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float().cpu().numpy()
        
        # Plot
        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Input Image')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask, cmap='gray')
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred, cmap='gray')
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved predictions to {save_path}")
    
    return fig


def visualize_overlay(images, masks, predictions, save_path=None, num_samples=5, alpha=0.5):
    """
    Visualize predictions as colored overlays on input images.
    
    Args:
        images (Tensor): Batch of input images (B, 3, H, W)
        masks (Tensor): Batch of ground truth masks (B, 1, H, W)
        predictions (Tensor): Batch of predicted masks (B, 1, H, W)
        save_path (str): Path to save the figure (optional)
        num_samples (int): Number of samples to visualize
        alpha (float): Transparency for overlay
    
    Returns:
        matplotlib.figure.Figure: The generated figure
    """
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 5 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Denormalize image
        img = denormalize(images[i].cpu())
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        # Get mask and prediction
        mask = masks[i, 0].cpu().numpy()
        
        pred = predictions[i, 0]
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float().cpu().numpy()
        
        # Create colored overlays
        gt_overlay = img.copy()
        gt_overlay[mask > 0.5] = gt_overlay[mask > 0.5] * (1 - alpha) + np.array([0, 1, 0]) * alpha
        
        pred_overlay = img.copy()
        pred_overlay[pred > 0.5] = pred_overlay[pred > 0.5] * (1 - alpha) + np.array([0, 0, 1]) * alpha
        
        # Plot
        axes[i, 0].imshow(gt_overlay)
        axes[i, 0].set_title('Ground Truth (Green)')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(pred_overlay)
        axes[i, 1].set_title('Prediction (Blue)')
        axes[i, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved overlay visualization to {save_path}")
    
    return fig


def plot_training_curves(history, save_path=None):
    """
    Plot training and validation curves.
    
    Args:
        history (dict): Dictionary containing training history with keys:
            - train_loss, val_loss
            - train_iou, val_iou
            - train_dice, val_dice
        save_path (str): Path to save the figure (optional)
    
    Returns:
        matplotlib.figure.Figure: The generated figure
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # IoU plot
    axes[1].plot(epochs, history['train_iou'], 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs, history['val_iou'], 'r-', label='Validation', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('IoU')
    axes[1].set_title('Training & Validation IoU')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Dice plot
    axes[2].plot(epochs, history['train_dice'], 'b-', label='Train', linewidth=2)
    axes[2].plot(epochs, history['val_dice'], 'r-', label='Validation', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Dice Score')
    axes[2].set_title('Training & Validation Dice')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    
    return fig


def save_sample_predictions(model, dataloader, device, save_dir, num_samples=10):
    """
    Save sample predictions from a trained model.
    
    Args:
        model: Trained segmentation model
        dataloader: Validation/test dataloader
        device: Device to run inference on
        save_dir (str): Directory to save predictions
        num_samples (int): Number of samples to save
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    saved = 0
    
    with torch.no_grad():
        for images, masks in dataloader:
            if saved >= num_samples:
                break
            
            images = images.to(device)
            predictions = model(images)
            
            batch_size = min(len(images), num_samples - saved)
            
            # Save each sample
            for i in range(batch_size):
                fig = visualize_predictions(
                    images[i:i+1],
                    masks[i:i+1],
                    predictions[i:i+1].cpu(),
                    num_samples=1
                )
                
                save_path = os.path.join(save_dir, f'prediction_{saved + 1:02d}.png')
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                saved += 1
    
    print(f"Saved {saved} prediction samples to {save_dir}")


if __name__ == '__main__':
    # Test visualization functions
    import torch
    
    # Create dummy data
    images = torch.randn(3, 3, 128, 128)
    masks = torch.randint(0, 2, (3, 1, 128, 128)).float()
    predictions = torch.randn(3, 1, 128, 128)
    
    # Test visualize_predictions
    fig = visualize_predictions(images, masks, predictions, num_samples=3)
    plt.show()
    
    # Test training curves
    history = {
        'train_loss': [0.8, 0.6, 0.4, 0.3, 0.25],
        'val_loss': [0.85, 0.65, 0.45, 0.35, 0.3],
        'train_iou': [0.5, 0.6, 0.7, 0.8, 0.85],
        'val_iou': [0.45, 0.55, 0.65, 0.75, 0.8],
        'train_dice': [0.6, 0.7, 0.8, 0.85, 0.9],
        'val_dice': [0.55, 0.65, 0.75, 0.8, 0.85]
    }
    
    fig = plot_training_curves(history)
    plt.show()
