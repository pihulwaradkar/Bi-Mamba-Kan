"""
Denoise INCART dataset specifically
"""

import os
import torch
import numpy as np
from tqdm import tqdm
from denoise_ecg import denoise_ecg_signal

def denoise_incart():
    input_dir = "data/incart_real_balanced"
    output_dir = "data/incart_denoised_balanced"
    
    print("="*70)
    print("DENOISING INCART BALANCED DATASET")
    print("="*70)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each split
    for split_name in ['train', 'val', 'test']:
        input_path = os.path.join(input_dir, f'{split_name}.pt')
        output_path = os.path.join(output_dir, f'{split_name}.pt')
        
        if not os.path.exists(input_path):
            print(f"⚠ Skipping {split_name}.pt (not found)")
            continue
        
        print(f"\n📊 Processing {split_name}.pt...")
        
        # Load data
        data = torch.load(input_path, weights_only=False)
        print(f"  Loaded: {type(data)}")
        
        # Handle different structures
        if isinstance(data, (list, tuple)):
            samples, labels = data
        elif isinstance(data, dict):
            print(f"  Dict keys: {list(data.keys())}")
            if 'samples' in data:
                samples = data['samples']
                labels = data.get('labels', None)
            elif 'data' in data:
                samples = data['data']
                labels = data.get('labels', None)
            else:
                print(f"  ERROR: Cannot find samples in dict")
                continue
        else:
            print(f"  ERROR: Unexpected structure: {type(data)}")
            continue
        
        # Convert to numpy
        if isinstance(samples, torch.Tensor):
            samples_np = samples.numpy()
        else:
            samples_np = np.array(samples)
        
        print(f"  Shape: {samples_np.shape}")
        print(f"  Denoising...")
        
        # Denoise
        denoised_samples = []
        for i in tqdm(range(len(samples_np)), desc=f"  {split_name}"):
            try:
                denoised = denoise_ecg_signal(samples_np[i], fs=360)
                denoised_samples.append(denoised)
            except Exception as e:
                print(f"    Error on sample {i}: {e}")
                denoised_samples.append(samples_np[i])  # Use original if denoising fails
        
        # Convert back to tensor
        denoised_tensor = torch.FloatTensor(np.array(denoised_samples))
        print(f"  Denoised shape: {denoised_tensor.shape}")
        
        # Save in same format as input
        if isinstance(data, dict):
            output_data = data.copy()
            if 'samples' in data:
                output_data['samples'] = denoised_tensor
            elif 'data' in data:
                output_data['data'] = denoised_tensor
        else:
            output_data = (denoised_tensor, labels)
        torch.save(output_data, output_path)
        
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  ✓ Saved: {output_path} ({size_mb:.1f} MB)")
    
    print("\n✓ INCART denoising complete!")

if __name__ == "__main__":
    denoise_incart()
