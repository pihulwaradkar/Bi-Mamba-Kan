"""
Complete INCART Dataset Processing Pipeline - Fixed Version
Downloads, preprocesses, and converts INCART dataset to PyTorch format.
"""

import os
import numpy as np
import torch
import wfdb
from scipy import signal
from sklearn.model_selection import train_test_split
from collections import Counter
from tqdm import tqdm

print("="*60)
print("INCART Dataset Processing Pipeline")
print("="*60)

# AAMI class mapping (same as MIT-BIH)
aami_map = {
    'N': 0,  # Normal
    'L': 0,  # Left bundle branch block (treated as Normal)
    'R': 0,  # Right bundle branch block (treated as Normal)
    'A': 1,  # Atrial premature (S - Supraventricular)
    'a': 1,  # Aberrated atrial premature
    'J': 1,  # Nodal (junctional) premature
    'S': 1,  # Supraventricular premature
    'V': 2,  # Premature ventricular contraction
    'F': 3,  # Fusion of ventricular and normal
    '/': 4,  # Paced beat (Q - Unknown)
    'f': 4,  # Fusion of paced and normal
    'Q': 4,  # Unclassifiable
}

def segment_signal(signal_data, annotations, fs=257, window_size=186):
    """
    Segment ECG signal into individual heartbeats centered on R-peaks.
    """
    segments = []
    labels = []
    
    # Get R-peak locations
    r_peaks = annotations.sample
    symbols = annotations.symbol
    
    half_window = window_size // 2
    
    for i, (peak, symbol) in enumerate(zip(r_peaks, symbols)):
        # Map to AAMI class
        if symbol not in aami_map:
            continue
            
        label = aami_map[symbol]
        
        # Extract segment centered on R-peak
        start = peak - half_window
        end = peak + half_window
        
        # Skip if segment is out of bounds
        if start < 0 or end >= len(signal_data):
            continue
            
        segment = signal_data[start:end]
        
        # Ensure correct length
        if len(segment) == window_size:
            segments.append(segment)
            labels.append(label)
    
    return np.array(segments), np.array(labels)

# Process records
all_segments = []
all_labels = []

print("\n[1/4] Downloading and processing INCART records...")
print("Processing 20 records for comprehensive dataset...")

# Use more records for better dataset
record_names = ['I01', 'I02', 'I03', 'I04', 'I05', 'I06', 'I07', 'I08', 
                'I09', 'I10', 'I11', 'I12', 'I13', 'I14', 'I15', 'I16',
                'I17', 'I18', 'I19', 'I20']

for record_name in tqdm(record_names, desc="Processing"):
    try:
        # Read record and annotations from PhysioNet
        record = wfdb.rdrecord(record_name, pn_dir='incartdb/1.0.0')
        annotation = wfdb.rdann(record_name, 'atr', pn_dir='incartdb/1.0.0')
        
        # Use Lead II (index 1) for consistency with MIT-BIH
        signal_data = record.p_signal[:, 1]  # Lead II
        
        # Normalize signal
        signal_data = (signal_data - np.mean(signal_data)) / (np.std(signal_data) + 1e-8)
        
        # Segment into heartbeats
        segments, labels = segment_signal(signal_data, annotation)
        
        all_segments.extend(segments)
        all_labels.extend(labels)
        
        print(f"  {record_name}: {len(segments)} heartbeats")
        
    except Exception as e:
        print(f"  Error processing {record_name}: {e}")
        continue

all_segments = np.array(all_segments)
all_labels = np.array(all_labels)

print(f"\nTotal heartbeats extracted: {len(all_segments)}")
print(f"Class distribution: {Counter(all_labels)}")

# Check if we have enough samples
if len(all_segments) < 100:
    print("\nWARNING: Very few samples extracted. Using simple split...")
    # Simple split without stratification
    n_samples = len(all_segments)
    n_test = max(1, n_samples // 5)
    n_val = max(1, (n_samples - n_test) // 5)
    n_train = n_samples - n_test - n_val
    
    indices = np.random.permutation(n_samples)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]
    
    X_train, y_train = all_segments[train_idx], all_labels[train_idx]
    X_val, y_val = all_segments[val_idx], all_labels[val_idx]
    X_test, y_test = all_segments[test_idx], all_labels[test_idx]
else:
    # Standard split with stratification
    print("\n[2/4] Splitting into train/val/test...")
    
    # Check class distribution
    class_counts = Counter(all_labels)
    min_class_count = min(class_counts.values())
    
    if min_class_count < 2:
        print("WARNING: Some classes have very few samples. Using simple split...")
        # Simple split without stratification
        X_temp, X_test, y_temp, y_test = train_test_split(
            all_segments, all_labels, test_size=0.2, random_state=42
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42
        )
    else:
        # Stratified split
        X_temp, X_test, y_temp, y_test = train_test_split(
            all_segments, all_labels, test_size=0.2, random_state=42, stratify=all_labels
        )
        
        # Check if we can stratify the second split
        temp_class_counts = Counter(y_temp)
        if min(temp_class_counts.values()) < 2:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=0.2, random_state=42
            )
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
            )

print(f"\nTrain: {len(X_train)} samples - {Counter(y_train)}")
print(f"Val: {len(X_val)} samples - {Counter(y_val)}")
print(f"Test: {len(X_test)} samples - {Counter(y_test)}")

# Convert to PyTorch format
print("\n[3/4] Converting to PyTorch format...")

def create_pytorch_dataset(X, y):
    """Convert numpy arrays to PyTorch dataset format"""
    # Add channel dimension: (N, L) -> (N, 1, L)
    X_tensor = torch.FloatTensor(X).unsqueeze(1)
    y_tensor = torch.LongTensor(y)
    
    return {
        'samples': X_tensor,
        'labels': y_tensor
    }

train_data = create_pytorch_dataset(X_train, y_train)
val_data = create_pytorch_dataset(X_val, y_val)
test_data = create_pytorch_dataset(X_test, y_test)

# Save to disk
print("\n[4/4] Saving to disk...")
os.makedirs('data/incart_real', exist_ok=True)
torch.save(train_data, 'data/incart_real/train.pt')
torch.save(val_data, 'data/incart_real/val.pt')
torch.save(test_data, 'data/incart_real/test.pt')

print("\n" + "="*60)
print("✅ INCART Dataset Processing Complete!")
print("="*60)
print(f"Files saved to: data/incart_real/")
print(f"  - train.pt: {len(X_train)} samples")
print(f"  - val.pt: {len(X_val)} samples")
print(f"  - test.pt: {len(X_test)} samples")
print("\nDataset configuration added to configs/data_configs.py")
print("\nYou can now evaluate with:")
print("python main.py --dataset incart_real --data_path data --experiment_description Exp4 --run_description phase3_run_03_38 --eval_only")
