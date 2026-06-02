import torch
import numpy as np
import os

data_path = r"data/incart_real_balanced/train.pt"
if not os.path.exists(data_path):
    print(f"Error: {data_path} not found.")
    exit(1)

try:
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    samples = data["samples"]
    labels = data["labels"]
    
    print(f"Dataset: INCART Real Balanced")
    print(f"Samples shape: {samples.shape}")
    print(f"Labels shape: {labels.shape}")
    
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    print(f"Unique labels: {unique_labels}")
    print(f"Label counts: {label_counts}")
    
    print(f"NaN check in samples: {np.isnan(samples).any()}")
    print(f"Inf check in samples: {np.isinf(samples).any()}")
    print(f"Samples Min: {np.min(samples)}, Max: {np.max(samples)}")
    
    if np.max(labels) >= 4:
        print(f"ERROR: Found label {np.max(labels)} which is >= num_classes (4)")
    
    # Check if any sample is purely zeros
    zeros_mask = np.all(samples == 0, axis=(1, 2))
    print(f"Samples that are all zeros: {np.sum(zeros_mask)}")

except Exception as e:
    print(f"Error diagnostic: {e}")
