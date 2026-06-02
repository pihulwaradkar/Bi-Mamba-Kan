"""
Generate UMAP Visualization for Trained Models

This script generates UMAP plots for existing trained models.
UMAP (Uniform Manifold Approximation and Projection) visualizes 
high-dimensional learned features in 2D space.

Usage:
    python generate_umap.py --checkpoint <path_to_checkpoint> --dataset <dataset_name>

Example:
    python generate_umap.py --checkpoint experiments_logs/Exp8/mit_seed1_01_06/checkpoint_best.pt --dataset mit_optimized
"""

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import ecgTransForm
from dataloader import data_generator
from configs.data_configs import get_dataset_class
from configs.hparams import get_hparams_class
from utils import to_device

def generate_umap_plot(checkpoint_path, dataset_name, output_dir=None):
    """
    Generate UMAP visualization for a trained model.
    
    Args:
        checkpoint_path: Path to model checkpoint
        dataset_name: Name of dataset (ptb, mit_optimized, incart_real_balanced)
        output_dir: Optional output directory (defaults to checkpoint directory)
    """
    
    # Check if umap is installed
    try:
        import umap
    except ImportError:
        print("ERROR: umap-learn is not installed!")
        print("Install with: pip install umap-learn")
        return
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load configs
    dataset_configs = get_dataset_class(dataset_name)()
    hparams = get_hparams_class(dataset_name)()
    
    # Load data
    print(f"Loading {dataset_name} dataset...")
    data_folder = dataset_name
    if 'incart_real' in dataset_name and not os.path.exists(os.path.join('data', dataset_name)):
        if os.path.exists(os.path.join('data', 'incart_real')):
            data_folder = 'incart_real'
    
    _, _, test_loader, _ = data_generator('data', data_folder, hparams.train_params)
    
    # Load model
    print(f"Loading model from {checkpoint_path}...")
    model = ecgTransForm(configs=dataset_configs, hparams=hparams)
    
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Remove 'module.' prefix if present (from DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    
    # Extract features
    print("Extracting features from test set...")
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for batches in test_loader:
            batches = to_device(batches, device)
            data = batches['samples'].float()
            labels = batches['labels'].long()
            
            # Use model output as features (logits)
            features = model(data)
            
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.cpu().numpy())
    
    features = np.vstack(features_list)
    labels = np.hstack(labels_list)
    
    print(f"Extracted {features.shape[0]} samples with {features.shape[1]} features")
    
    # Compute UMAP embedding
    print("Computing UMAP embedding (this may take a minute)...")
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric='euclidean',
        random_state=42,
        verbose=True
    )
    embedding = reducer.fit_transform(features)
    
    # Create output directory
    if output_dir is None:
        output_dir = os.path.dirname(checkpoint_path)
    
    umap_dir = os.path.join(output_dir, 'umap_plots')
    os.makedirs(umap_dir, exist_ok=True)
    
    # Get class names
    class_names = dataset_configs.class_names
    
    # Normalize labels for colormap
    max_label = len(class_names) - 1 if len(class_names) > 1 else 1
    norm_labels = labels / max_label if max_label > 0 else labels
    
    # Create colormap
    paired = plt.cm.get_cmap('Paired', 12)
    num_classes = len(class_names)
    if num_classes <= 5:
        new_colors = [paired(0), paired(1), paired(2), paired(4), paired(6)][:num_classes]
    else:
        new_colors = [paired(i) for i in range(0, 12, 12//num_classes)][:num_classes]
    new_cmap = ListedColormap(new_colors)
    
    # Plot
    print("Generating UMAP plot...")
    font = {'family': 'Times New Roman', 'weight': 'bold', 'size': 17}
    plt.rc('font', **font)
    
    plt.figure(figsize=(16, 10))
    scatter = plt.scatter(
        embedding[:, 0], 
        embedding[:, 1], 
        c=norm_labels, 
        cmap=new_cmap, 
        s=15, 
        alpha=0.6
    )
    
    handles, _ = scatter.legend_elements(prop='colors')
    plt.legend(handles, class_names, title="Classes", loc='best')
    plt.title("UMAP Visualization of Learned Features", fontsize=20, fontweight='bold')
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    
    # Save
    output_path = os.path.join(umap_dir, 'umap_.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"\n✓ UMAP plot saved to: {output_path}")
    print(f"✓ Open with: explorer \"{umap_dir}\"")
    
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate UMAP visualization for trained models')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, required=True, 
                        help='Dataset name (ptb, mit_optimized, incart_real_balanced)')
    parser.add_argument('--output', type=str, default=None, 
                        help='Output directory (default: checkpoint directory)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("UMAP Visualization Generator")
    print("="*70)
    
    generate_umap_plot(args.checkpoint, args.dataset, args.output)
    
    print("\n" + "="*70)
    print("Done!")
    print("="*70)
