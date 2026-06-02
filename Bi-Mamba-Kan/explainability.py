import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.interpolate import interp1d

class GradCAM1D:
    """
    Grad-CAM for 1D signals (ECG).
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.hooks = []
        self.hooks.append(self.target_layer.register_forward_hook(self.save_activation))
        # Note: register_full_backward_hook is recommended for modern PyTorch
        self.hooks.append(self.target_layer.register_full_backward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple (tensor, ); we want the tensor
        self.gradients = grad_output[0]

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def generate(self, input_tensor, class_idx=None):
        """
        Generate Grad-CAM heatmap.
        Args:
            input_tensor: (Batch, Channels, Length) - Standard input to model
            class_idx: Int (Target class index). If None, uses predicted class.
        """
        self.model.eval()
        self.model.zero_grad()
        
        # 1. Forward Pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        # 2. Backward Pass for Target Class
        # Create one-hot target
        one_hot = torch.zeros_like(output)
        one_hot[0][class_idx] = 1
        
        output.backward(gradient=one_hot, retain_graph=True)
        
        # 3. Compute Weights (Global Average Pooling of Gradients)
        # Gradients shape: (Batch, Channels, Length) -> Pooled: (Batch, Channels)
        pooled_gradients = torch.mean(self.gradients, dim=2)
        
        # 4. Weighted Combination of Feature Maps
        # Activations shape: (Batch, Channels, Length)
        activations = self.activations.detach()
        
        # We multiply each channel by its gradient importance weight
        for i in range(activations.shape[1]):
            activations[:, i, :] *= pooled_gradients[:, i].unsqueeze(-1)
            
        # 5. Average across channels to get heatmap
        heatmap = torch.mean(activations, dim=1).squeeze()
        
        # 6. Apply ReLU (We only care about features that have a POSITIVE influence)
        heatmap = F.relu(heatmap)
        
        # 7. Normalize (0 to 1)
        if torch.max(heatmap) > 0:
            heatmap /= torch.max(heatmap)
            
        return heatmap.cpu().numpy()


def compute_saliency_map(model, input_tensor, class_idx=None):
    """
    Compute Vanilla Saliency Map (Input Gradients).
    """
    model.eval()
    
    # Enable gradients for input
    input_tensor.requires_grad_()
    
    # Forward pass
    output = model(input_tensor)
    
    if class_idx is None:
        class_idx = torch.argmax(output, dim=1).item()
        
    # Zero grads
    model.zero_grad()
    
    # Backward pass for score of target class
    score = output[0, class_idx]
    score.backward()
    
    # Get gradient w.r.t input
    saliency = input_tensor.grad.data.abs()
    
    # If multi-channel input (e.g., 12-lead), take max across channels
    # For single lead (1, 1, 187), this just squeezes
    saliency, _ = torch.max(saliency, dim=1)
    
    return saliency.squeeze().cpu().numpy()


def plot_explanation(signal, heatmap, saliency, title="ECG Explanation", save_path=None):
    """
    Plot the original signal overlaid with Grad-CAM and Saliency.
    """
    # Normalize signal for plotting
    signal = (signal - np.min(signal)) / (np.max(signal) - np.min(signal) + 1e-8)
    
    # Interpolate Heatmap to match Signal Length
    x_heatmap = np.linspace(0, len(signal), len(heatmap))
    f = interp1d(x_heatmap, heatmap, kind='linear')
    x_new = np.linspace(0, len(signal), len(signal))
    heatmap_upsampled = f(x_new)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Plot 1: Grad-CAM
    ax1.plot(signal, 'k', label='ECG Signal', linewidth=1)
    # Create an extent for the imshow to stretch it across the plot
    im = ax1.imshow(heatmap_upsampled.reshape(1, -1), aspect='auto', cmap='jet', alpha=0.5, 
               extent=[0, len(signal), 0, 1])
    ax1.set_title(f"{title} - Grad-CAM (Regional Importance)")
    ax1.legend()
    plt.colorbar(im, ax=ax1, label="Importance")
    
    # Plot 2: Saliency Map
    ax2.plot(signal, 'k', label='ECG Signal', alpha=0.5)
    ax2.plot(saliency, 'r', label='Saliency', linewidth=1)
    ax2.set_title(f"{title} - Saliency Map (Fine-grained Details)")
    ax2.legend()
    ax2.set_xlabel("Time Steps")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close() # Use close() instead of show() to avoid blocking

def visualize_explanation(model, dataset_loader, device, save_dir, num_samples=3):
    """
    Trainer-compatible wrapper for generating visualizations.
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    # Target Layer: Last CBAM block in the model
    target_layer = model.crm[-1]
    grad_cam = GradCAM1D(model, target_layer)
    
    # Get samples
    batch = next(iter(dataset_loader))
    samples = batch['samples'].float().to(device)
    labels = batch['labels'].long().to(device)
    
    count = 0
    for i in range(min(num_samples, len(samples))):
        input_tensor = samples[i:i+1] # (1, 1, 187)
        true_label = labels[i].item()
        
        # Generate Heatmap and Saliency
        heatmap = grad_cam.generate(input_tensor)
        saliency = compute_saliency_map(model, input_tensor)
        
        # Plot
        save_path = os.path.join(save_dir, f"sample_{i}_label_{true_label}.png")
        plot_explanation(input_tensor.squeeze().cpu().detach().numpy(), 
                         heatmap, 
                         saliency, 
                         title=f"Sample_{i}_Label_{true_label}",
                         save_path=save_path)
        count += 1
    
    grad_cam.remove_hooks()
    print(f"Generated {count} explanations in {save_dir}")

# --- Example Usage Function ---
def run_explanation(model, sample_input, target_layer_name='crm'):
    """
    Helper to run the whole pipeline.
    """
    # 1. Identify Target Layer
    # For your architecture, 'crm' (The CBAM block) or 'conv_block3' are good choices.
    # We need to access the module by name or direct reference.
    
    if target_layer_name == 'crm':
        # crm is a Sequential, we usually hook the LAST block
        target_layer = model.crm[-1] 
    elif target_layer_name == 'conv_block3':
        target_layer = model.conv_block3
    else:
        raise ValueError("Unknown target layer. Use 'crm' or 'conv_block3'")
        
    # 2. Initialize GradCAM
    grad_cam = GradCAM1D(model, target_layer)
    
    # 3. Generate Maps
    # Ensure input is (1, C, L)
    if len(sample_input.shape) == 2:
        sample_input = sample_input.unsqueeze(0)
        
    heatmap = grad_cam.generate(sample_input)
    saliency = compute_saliency_map(model, sample_input)
    
    # 4. Clean up hooks
    grad_cam.remove_hooks()
    
    # 5. Visualize
    plot_explanation(sample_input.squeeze().cpu().detach().numpy(), 
                          heatmap, 
                          saliency, 
                          title="Arrhythmia_Detection")
