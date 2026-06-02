"""
ECG Signal Denoising Pipeline
Implements multiple denoising techniques for ECG signals
"""

import numpy as np
import pywt
from scipy.signal import butter, filtfilt, medfilt
import torch
import os
from tqdm import tqdm


def wavelet_denoise(signal, wavelet='db6', level=6):
    """
    Denoise ECG signal using wavelet decomposition
    
    Args:
        signal: 1D ECG signal
        wavelet: Wavelet type (db6 is good for ECG)
        level: Decomposition level
    
    Returns:
        Denoised signal
    """
    # Handle batch dimension if present
    if len(signal.shape) > 1:
        return np.array([wavelet_denoise(s, wavelet, level) for s in signal])
    
    # Wavelet decomposition
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    
    # Threshold estimation using MAD (Median Absolute Deviation)
    sigma = (1/0.6745) * np.median(np.abs(coeffs[-level]))
    threshold = sigma * np.sqrt(2 * np.log(len(signal)))
    
    # Soft thresholding on detail coefficients
    coeffs_thresh = [coeffs[0]]  # Keep approximation coefficients
    for i in range(1, len(coeffs)):
        coeffs_thresh.append(pywt.threshold(coeffs[i], threshold, mode='soft'))
    
    # Reconstruct signal
    denoised = pywt.waverec(coeffs_thresh, wavelet)
    
    # Handle length mismatch
    if len(denoised) > len(signal):
        denoised = denoised[:len(signal)]
    elif len(denoised) < len(signal):
        denoised = np.pad(denoised, (0, len(signal) - len(denoised)), mode='edge')
    
    return denoised


def bandpass_filter(signal, lowcut=0.5, highcut=45, fs=360, order=4):
    """
    Apply Butterworth bandpass filter
    
    Args:
        signal: ECG signal
        lowcut: Low cutoff frequency (Hz)
        highcut: High cutoff frequency (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order
    
    Returns:
        Filtered signal
    """
    # Handle batch dimension
    if len(signal.shape) > 1:
        return np.array([bandpass_filter(s, lowcut, highcut, fs, order) for s in signal])
    
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # Ensure frequencies are in valid range
    low = max(0.001, min(low, 0.999))
    high = max(0.001, min(high, 0.999))
    
    if low >= high:
        return signal
    
    b, a = butter(order, [low, high], btype='band')
    filtered = filtfilt(b, a, signal)
    
    return filtered


def remove_impulse_noise(signal, kernel_size=5):
    """
    Remove impulse noise using median filter
    
    Args:
        signal: ECG signal
        kernel_size: Median filter kernel size (must be odd)
    
    Returns:
        Filtered signal
    """
    # Handle batch dimension
    if len(signal.shape) > 1:
        return np.array([remove_impulse_noise(s, kernel_size) for s in signal])
    
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    return medfilt(signal, kernel_size=kernel_size)


def denoise_ecg_signal(signal, apply_wavelet=True, apply_bandpass=True, 
                       apply_median=True, fs=360):
    """
    Apply complete denoising pipeline
    
    Args:
        signal: ECG signal (can be 1D or 2D batch)
        apply_wavelet: Whether to apply wavelet denoising
        apply_bandpass: Whether to apply bandpass filter
        apply_median: Whether to apply median filter
        fs: Sampling frequency
    
    Returns:
        Denoised signal
    """
    denoised = signal.copy()
    
    # Apply filters in order
    if apply_bandpass:
        denoised = bandpass_filter(denoised, lowcut=0.5, highcut=45, fs=fs)
    
    if apply_median:
        denoised = remove_impulse_noise(denoised, kernel_size=5)
    
    if apply_wavelet:
        denoised = wavelet_denoise(denoised, wavelet='db6', level=6)
    
    return denoised


def denoise_dataset(data_path, output_path, dataset_name='dataset'):
    """
    Denoise an entire dataset and save
    
    Args:
        data_path: Path to original dataset (PT file)
        output_path: Path to save denoised dataset
        dataset_name: Name for logging
    """
    print(f"\n{'='*60}")
    print(f"Denoising {dataset_name}")
    print(f"{'='*60}")
    
    # Load dataset
    print(f"Loading data from: {data_path}")
    data = torch.load(data_path)
    
    # Denoise each split
    for split in ['samples_train', 'samples_val', 'samples_test']:
        if split in data:
            print(f"\nDenoising {split}...")
            samples = data[split]
            
            # Convert to numpy
            if isinstance(samples, torch.Tensor):
                samples_np = samples.numpy()
            else:
                samples_np = np.array(samples)
            
            # Denoise
            print(f"  Shape: {samples_np.shape}")
            denoised_samples = []
            
            for i in tqdm(range(len(samples_np)), desc=f"  Processing {split}"):
                denoised = denoise_ecg_signal(samples_np[i], fs=360)
                denoised_samples.append(denoised)
            
            # Convert back to tensor
            data[split] = torch.FloatTensor(np.array(denoised_samples))
            print(f"  Denoised shape: {data[split].shape}")
    
    # Save denoised dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"\nSaving denoised data to: {output_path}")
    torch.save(data, output_path)
    print(f"✓ Denoising complete for {dataset_name}!")
    
    return data


if __name__ == "__main__":
    # Test with a simple signal
    import matplotlib.pyplot as plt
    
    # Generate test signal
    t = np.linspace(0, 1, 360)
    clean_signal = np.sin(2 * np.pi * 5 * t)  # 5 Hz sine wave
    
    # Add noise
    noise = 0.5 * np.random.randn(len(t))
    noisy_signal = clean_signal + noise
    
    # Denoise
    denoised = denoise_ecg_signal(noisy_signal)
    
    # Plot
    plt.figure(figsize=(12, 4))
    plt.plot(t, noisy_signal, label='Noisy', alpha=0.7)
    plt.plot(t, denoised, label='Denoised', linewidth=2)
    plt.plot(t, clean_signal, label='Clean', linestyle='--', alpha=0.7)
    plt.legend()
    plt.title('ECG Denoising Test')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('denoising_test.png', dpi=150)
    print("Test plot saved to denoising_test.png")
