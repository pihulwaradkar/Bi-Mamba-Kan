"""
SMOTE Preprocessing for INCART and ECG Arrhythmia Datasets
Balances minority classes using Synthetic Minority Over-sampling Technique
"""
import os
import sys
import torch
import numpy as np
from collections import Counter

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    print("Error: imbalanced-learn not installed")
    print("Please install: pip install imbalanced-learn")
    sys.exit(1)

def apply_smote_to_dataset(input_path, output_path, dataset_name, k_neighbors=3):
    """
    Apply SMOTE to balance classes in the dataset
    
    Args:
        input_path: Path to original .pt file
        output_path: Path to save SMOTE-balanced .pt file
        dataset_name: Name of dataset for logging
        k_neighbors: Number of neighbors for SMOTE (default 3 for small classes)
    """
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
    
    # Reshape for SMOTE (needs 2D input)
    n_samples, n_channels, seq_len = samples.shape
    samples_2d = samples.reshape(n_samples, -1)
    
    # Apply SMOTE
    print(f"\nApplying SMOTE (k_neighbors={k_neighbors})...")
    try:
        smote = SMOTE(sampling_strategy='not majority', k_neighbors=k_neighbors, random_state=42)
        samples_resampled, labels_resampled = smote.fit_resample(samples_2d, labels)
        
        # Reshape back to original format
        samples_resampled = samples_resampled.reshape(-1, n_channels, seq_len)
        
        print(f"\nSMOTE-balanced dataset:")
        print(f"  Shape: {samples_resampled.shape}")
        print(f"  Class distribution: {Counter(labels_resampled)}")
        
        # Save balanced dataset
        balanced_data = {
            'samples': samples_resampled,
            'labels': labels_resampled
        }
        torch.save(balanced_data, output_path)
        print(f"\n✓ Saved to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ SMOTE failed: {e}")
        print(f"  This might happen if minority class has too few samples")
        print(f"  Copying original data instead...")
        torch.save(data, output_path)
        return False

def main():
    # Create output directories
    os.makedirs("data/incart_real_smote", exist_ok=True)
    os.makedirs("data/ecg_arrhythmia_smote", exist_ok=True)
    
    # Process INCART dataset
    for split in ['train', 'val', 'test']:
        input_path = f"data/incart_real_large/{split}.pt"
        output_path = f"data/incart_real_smote/{split}.pt"
        
        if os.path.exists(input_path):
            # Only apply SMOTE to training set
            if split == 'train':
                apply_smote_to_dataset(input_path, output_path, f"INCART {split}", k_neighbors=3)
            else:
                # Copy val/test without SMOTE
                data = torch.load(input_path)
                torch.save(data, output_path)
                print(f"✓ Copied {split} set (no SMOTE)")
        else:
            print(f"✗ File not found: {input_path}")
    
    # Process ECG Arrhythmia dataset
    for split in ['train', 'val', 'test']:
        input_path = f"data/ecg_arrhythmia_large/{split}.pt"
        output_path = f"data/ecg_arrhythmia_smote/{split}.pt"
        
        if os.path.exists(input_path):
            # ECG Arrhythmia is already balanced, but we can still apply SMOTE for augmentation
            if split == 'train':
                # Use higher k_neighbors since classes are balanced
                apply_smote_to_dataset(input_path, output_path, f"ECG Arrhythmia {split}", k_neighbors=5)
            else:
                data = torch.load(input_path)
                torch.save(data, output_path)
                print(f"✓ Copied {split} set (no SMOTE)")
        else:
            print(f"✗ File not found: {input_path}")
    
    print(f"\n{'='*60}")
    print("SMOTE preprocessing complete!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
