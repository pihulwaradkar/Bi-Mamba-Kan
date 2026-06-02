"""
Custom Oversampling for INCART and ECG Arrhythmia Datasets
Balances minority classes using nearest-neighbor interpolation (SMOTE-like)
"""
import os
import torch
import numpy as np
from collections import Counter

def oversample_minority_classes(samples, labels, target_samples_per_class=None):
    """
    Oversample minority classes to balance the dataset
    
    Args:
        samples: numpy array of shape (n_samples, n_channels, seq_len)
        labels: numpy array of shape (n_samples,)
        target_samples_per_class: target number of samples per class (default: max class count)
    
    Returns:
        balanced_samples, balanced_labels
    """
    unique_classes = np.unique(labels)
    class_counts = Counter(labels)
    
    if target_samples_per_class is None:
        # Target is the count of the majority class
        target_samples_per_class = max(class_counts.values())
    
    balanced_samples = []
    balanced_labels = []
    
    for cls in unique_classes:
        cls_indices = np.where(labels == cls)[0]
        cls_samples = samples[cls_indices]
        cls_count = len(cls_indices)
        
        # Add all original samples
        balanced_samples.append(cls_samples)
        balanced_labels.extend([cls] * cls_count)
        
        # Generate synthetic samples if needed
        if cls_count < target_samples_per_class:
            n_synthetic = target_samples_per_class - cls_count
            print(f"  Class {cls}: {cls_count} → {target_samples_per_class} (+{n_synthetic} synthetic)")
            
            # Generate synthetic samples using nearest-neighbor interpolation
            for _ in range(n_synthetic):
                # Randomly select two samples from this class
                idx1, idx2 = np.random.choice(cls_count, size=2, replace=True)
                sample1 = cls_samples[idx1]
                sample2 = cls_samples[idx2]
                
                # Interpolate with random weight
                alpha = np.random.uniform(0.3, 0.7)
                synthetic_sample = alpha * sample1 + (1 - alpha) * sample2
                
                # Add small noise for diversity
                noise = np.random.normal(0, 0.02, synthetic_sample.shape)
                synthetic_sample = synthetic_sample + noise
                
                balanced_samples.append(synthetic_sample[np.newaxis, :, :])
                balanced_labels.append(cls)
        else:
            print(f"  Class {cls}: {cls_count} (majority class, no oversampling)")
    
    balanced_samples = np.concatenate(balanced_samples, axis=0)
    balanced_labels = np.array(balanced_labels)
    
    # Shuffle
    indices = np.random.permutation(len(balanced_labels))
    balanced_samples = balanced_samples[indices]
    balanced_labels = balanced_labels[indices]
    
    return balanced_samples, balanced_labels

def process_dataset(input_path, output_path, dataset_name, target_samples=None):
    """Process a single dataset file"""
    print(f"\n{'='*60}")
    print(f"Processing {dataset_name}")
    print(f"{'='*60}")
    
    # Load original data
    data = torch.load(input_path)
    samples = np.array(data['samples'])
    labels = np.array(data['labels'])
    
    print(f"\nOriginal dataset:")
    print(f"  Shape: {samples.shape}")
    print(f"  Class distribution: {Counter(labels)}")
    
    # Apply oversampling
    print(f"\nApplying oversampling...")
    balanced_samples, balanced_labels = oversample_minority_classes(
        samples, labels, target_samples_per_class=target_samples
    )
    
    print(f"\nBalanced dataset:")
    print(f"  Shape: {balanced_samples.shape}")
    print(f"  Class distribution: {Counter(balanced_labels)}")
    
    # Save balanced dataset
    balanced_data = {
        'samples': balanced_samples,
        'labels': balanced_labels
    }
    torch.save(balanced_data, output_path)
    print(f"\n✓ Saved to: {output_path}")

def main():
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create output directories
    os.makedirs("data/incart_real_balanced", exist_ok=True)
    os.makedirs("data/ecg_arrhythmia_balanced", exist_ok=True)
    
    # Process INCART dataset
    print("\n" + "="*60)
    print("INCART DATASET BALANCING")
    print("="*60)
    
    for split in ['train', 'val', 'test']:
        input_path = f"data/incart_real_large/{split}.pt"
        output_path = f"data/incart_real_balanced/{split}.pt"
        
        if os.path.exists(input_path):
            if split == 'train':
                # Balance to ~5000 samples per class (reasonable for 4 classes)
                process_dataset(input_path, output_path, f"INCART {split}", target_samples=5000)
            else:
                # Copy val/test without oversampling
                data = torch.load(input_path)
                torch.save(data, output_path)
                print(f"\n✓ Copied {split} set (no oversampling)")
        else:
            print(f"\n✗ File not found: {input_path}")
    
    # Process ECG Arrhythmia dataset
    print("\n" + "="*60)
    print("ECG ARRHYTHMIA DATASET BALANCING")
    print("="*60)
    
    for split in ['train', 'val', 'test']:
        input_path = f"data/ecg_arrhythmia_large/{split}.pt"
        output_path = f"data/ecg_arrhythmia_balanced/{split}.pt"
        
        if os.path.exists(input_path):
            if split == 'train':
                # Augment to ~1500 samples per class (3x original size)
                process_dataset(input_path, output_path, f"ECG Arrhythmia {split}", target_samples=1500)
            else:
                data = torch.load(input_path)
                torch.save(data, output_path)
                print(f"\n✓ Copied {split} set (no oversampling)")
        else:
            print(f"\n✗ File not found: {input_path}")
    
    print(f"\n{'='*60}")
    print("OVERSAMPLING COMPLETE!")
    print(f"{'='*60}")
    print("\nNew datasets created:")
    print("  - data/incart_real_balanced/")
    print("  - data/ecg_arrhythmia_balanced/")

if __name__ == "__main__":
    main()
