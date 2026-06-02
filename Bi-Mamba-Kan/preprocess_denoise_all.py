"""
Preprocess and denoise all ECG datasets
Creates denoised versions of INCART, MIT-BIH, and PTB datasets
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm
from denoise_ecg import denoise_ecg_signal

def denoise_split_dataset(input_dir, output_dir, dataset_name='dataset'):
    """
    Denoise a dataset with separate train/val/test files
    
    Args:
        input_dir: Directory with train.pt, val.pt, test.pt
        output_dir: Directory to save denoised files
        dataset_name: Name for logging
    """
    print(f"\n{'='*60}")
    print(f"Denoising {dataset_name}")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")
    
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
        data = torch.load(input_path)
        print(f"  Loaded data structure: {type(data)}")
        
        # Handle different data structures
        if isinstance(data, dict):
            if 'samples' in data:
                samples_key = 'samples'
            elif 'data' in data:
                samples_key = 'data'
            else:
                samples_key = list(data.keys())[0]
            
            samples = data[samples_key]
            labels = data.get('labels', None)
        elif isinstance(data, (list, tuple)) and len(data) == 2:
            samples, labels = data
        else:
            samples = data
            labels = None
        
        # Convert to numpy
        if isinstance(samples, torch.Tensor):
            samples_np = samples.numpy()
        else:
            samples_np = np.array(samples)
        
        print(f"  Shape: {samples_np.shape}")
        print(f"  Denoising with wavelet + bandpass + median filtering...")
        
        # Denoise each sample
        denoised_samples = []
        for i in tqdm(range(len(samples_np)), desc=f"  {split_name}"):
            denoised = denoise_ecg_signal(samples_np[i], fs=360)
            denoised_samples.append(denoised)
        
        # Convert back to tensor
        denoised_tensor = torch.FloatTensor(np.array(denoised_samples))
        print(f"  Denoised shape: {denoised_tensor.shape}")
        
        # Save with same structure as input
        if isinstance(data, dict):
            output_data = data.copy()
            output_data[samples_key] = denoised_tensor
        elif isinstance(data, (list, tuple)):
            output_data = [denoised_tensor, labels]
        else:
            output_data = denoised_tensor
        
        # Save
        torch.save(output_data, output_path)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  ✓ Saved: {output_path} ({size_mb:.1f} MB)")
    
    print(f"\n✓ Denoising complete for {dataset_name}!")
    return True


def main():
    # Base data directory
    data_dir = "data"
    
    # Dataset configurations
    datasets_to_denoise = [
        {
            'name': 'INCART (Balanced)',
            'input_dir': os.path.join(data_dir, 'incart_real_balanced'),
            'output_dir': os.path.join(data_dir, 'incart_denoised_balanced')
        },
        {
            'name': 'MIT-BIH',
            'input_dir': os.path.join(data_dir, 'mit'),
            'output_dir': os.path.join(data_dir, 'mit_denoised')
        },
        {
            'name': 'PTB',
            'input_dir': os.path.join(data_dir, 'ptb'),
            'output_dir': os.path.join(data_dir, 'ptb_denoised')
        }
    ]
    
    print("\n" + "="*70)
    print("ECG DATASET DENOISING PIPELINE")
    print("="*70)
    
    # Check which datasets exist
    datasets_exist = []
    for dataset in datasets_to_denoise:
        if os.path.exists(dataset['input_dir']):
            datasets_exist.append(dataset)
            print(f"✓ Found: {dataset['name']}")
        else:
            print(f"✗ Not found: {dataset['name']} at {dataset['input_dir']}")
    
    if not datasets_exist:
        print("\n❌ No datasets found. Please check data paths.")
        return
    
    print(f"\n📊 Will denoise {len(datasets_exist)} dataset(s)")
    
    # Denoise each dataset
    success_count = 0
    for dataset in datasets_exist:
        try:
            success = denoise_split_dataset(
                input_dir=dataset['input_dir'],
                output_dir=dataset['output_dir'],
                dataset_name=dataset['name']
            )
            if success:
                success_count += 1
        except Exception as e:
            print(f"\n❌ Error denoising {dataset['name']}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*70)
    print(f"✓ DENOISING PIPELINE COMPLETE ({success_count}/{len(datasets_exist)} successful)")
    print("="*70)
    print("\nDenoised datasets saved:")
    for dataset in datasets_exist:
        output_dir = dataset['output_dir']
        if os.path.exists(output_dir):
            # Calculate total size
            total_size = 0
            for fname in ['train.pt', 'val.pt', 'test.pt']:
                fpath = os.path.join(output_dir, fname)
                if os.path.exists(fpath):
                    total_size += os.path.getsize(fpath)
            size_mb = total_size / (1024 * 1024)
            print(f"  • {dataset['name']}: {output_dir} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
