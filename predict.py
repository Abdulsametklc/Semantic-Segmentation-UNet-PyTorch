"""
U-Net Prediction Script

This script loads a trained U-Net model and generates predictions
on the validation set with visualizations.
"""

import os
import argparse

import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from models import UNet
from utils import (
    get_dataloaders,
    get_val_transforms,
    calculate_iou,
    calculate_dice,
    visualize_predictions,
    visualize_overlay
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Generate predictions with trained U-Net')
    
    parser.add_argument('--checkpoint', type=str, default='./outputs/checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Directory for dataset')
    parser.add_argument('--output-dir', type=str, default='./outputs/predictions',
                        help='Directory for prediction outputs')
    parser.add_argument('--image-size', type=int, default=128,
                        help='Input image size')
    parser.add_argument('--num-samples', type=int, default=10,
                        help='Number of samples to visualize')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size for inference')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (auto, cpu, cuda)')
    
    return parser.parse_args()


def get_device(device_arg):
    """Get the appropriate device."""
    if device_arg == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_arg)


def evaluate_model(model, dataloader, device):
    """Evaluate model and return metrics."""
    model.eval()
    total_iou = 0.0
    total_dice = 0.0
    num_batches = 0
    
    print("Evaluating model...")
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Evaluation'):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            
            iou = calculate_iou(outputs, masks)
            dice = calculate_dice(outputs, masks)
            
            total_iou += iou
            total_dice += dice
            num_batches += 1
    
    return {
        'iou': total_iou / num_batches,
        'dice': total_dice / num_batches
    }


def generate_predictions(model, dataloader, device, output_dir, num_samples=10):
    """Generate and save prediction visualizations."""
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    
    all_images = []
    all_masks = []
    all_preds = []
    
    print(f"Generating predictions for {num_samples} samples...")
    
    with torch.no_grad():
        for images, masks in dataloader:
            if len(all_images) * images.shape[0] >= num_samples:
                break
            
            images = images.to(device)
            outputs = model(images)
            
            all_images.append(images.cpu())
            all_masks.append(masks)
            all_preds.append(outputs.cpu())
    
    # Concatenate all batches
    all_images = torch.cat(all_images, dim=0)[:num_samples]
    all_masks = torch.cat(all_masks, dim=0)[:num_samples]
    all_preds = torch.cat(all_preds, dim=0)[:num_samples]
    
    # Save individual predictions
    print("Saving individual predictions...")
    for i in range(num_samples):
        fig = visualize_predictions(
            all_images[i:i+1],
            all_masks[i:i+1],
            all_preds[i:i+1],
            num_samples=1
        )
        save_path = os.path.join(output_dir, f'prediction_{i+1:02d}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    # Save grid visualization
    print("Saving grid visualization...")
    fig = visualize_predictions(
        all_images,
        all_masks,
        all_preds,
        save_path=os.path.join(output_dir, 'predictions_grid.png'),
        num_samples=min(5, num_samples)
    )
    plt.close(fig)
    
    # Save overlay visualization
    print("Saving overlay visualization...")
    fig = visualize_overlay(
        all_images,
        all_masks,
        all_preds,
        save_path=os.path.join(output_dir, 'predictions_overlay.png'),
        num_samples=min(5, num_samples)
    )
    plt.close(fig)
    
    print(f"Saved {num_samples} predictions to {output_dir}")


def main():
    args = parse_args()
    
    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get model configuration from checkpoint
    saved_args = checkpoint.get('args', {})
    bilinear = saved_args.get('bilinear', False)
    
    # Create model
    model = UNet(n_channels=3, n_classes=1, bilinear=bilinear)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded (trained for {checkpoint['epoch']} epochs)")
    print(f"Best validation Dice: {checkpoint['val_dice']:.4f}")
    print(f"Best validation IoU: {checkpoint['val_iou']:.4f}")
    
    # Get dataloader
    val_transform = get_val_transforms(args.image_size)
    _, val_loader = get_dataloaders(
        root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=0,
        train_transform=val_transform,
        val_transform=val_transform
    )
    
    # Evaluate model
    metrics = evaluate_model(model, val_loader, device)
    print(f"\nEvaluation Results:")
    print(f"{'='*40}")
    print(f"IoU:  {metrics['iou']:.4f}")
    print(f"Dice: {metrics['dice']:.4f}")
    print(f"{'='*40}")
    
    # Generate predictions
    generate_predictions(model, val_loader, device, args.output_dir, args.num_samples)
    
    # Save metrics to file
    metrics_path = os.path.join(args.output_dir, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write("U-Net Segmentation Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"IoU:  {metrics['iou']:.4f}\n")
        f.write(f"Dice: {metrics['dice']:.4f}\n")
    
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == '__main__':
    main()
