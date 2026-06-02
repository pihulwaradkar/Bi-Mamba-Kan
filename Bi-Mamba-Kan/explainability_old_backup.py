import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from models import ecgTransForm
from configs.data_configs import get_dataset_class
from configs.hparams import get_hparams_class

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple, take the first element
        self.gradients = grad_output[0] 

    def __call__(self, x_input, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(x_input)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute Grad-CAM
        # Average gradients across temporal dimension (global average pooling of gradients) or channel?
        # Standard Grad-CAM: Global Avg Pool of Gradients across channels NO -> Across SPATIAL dims (here Temporal)
        # Weights alpha_k = GlobalAveragePooling(Gradients_k)
        
        # Gradients: (Batch, Channels, Time)
        # Weights: (Batch, Channels, 1)
        pooled_gradients = torch.mean(self.gradients, dim=2, keepdim=True)
        
        # Activations: (Batch, Channels, Time)
        # Weigh activations by pooled gradients
        # weighted_activations = weights * activations
        weighted_activations = pooled_gradients * self.activations
        
        # Sum across channels to get heatmap
        # (Batch, 1, Time)
        heatmap = torch.sum(weighted_activations, dim=1, keepdim=True)
        
        # ReLU
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        return heatmap, output, class_idx

def visualize_explanation(model, dataset_loader, device, save_dir, num_samples=3):
    """
    Generate and save Grad-CAM visualizations.
    """
    model.eval()
    
    # Target Layer: The output of the convolutional block before Transformer
    # In ecgTransForm, `crm` (Channel Recalibration Module) is the last conv part.
    # self.crm is an nn.Sequential. Let's hook the last block of it, or just use `crm` output?
    # `crm` output is passed to trans_proj then transformer.
    # Let's target `model.crm`
    target_layer = model.crm
    
    grad_cam = GradCAM(model, target_layer)
    
    # Get a batch
    batch = next(iter(dataset_loader))
    samples = batch['samples'].float().to(device)
    labels = batch['labels'].long().to(device)
    
    os.makedirs(save_dir, exist_ok=True)
    
    count = 0
    for i in range(len(samples)):
        if count >= num_samples:
            break
            
        input_tensor = samples[i:i+1] # (1, 1, 187)
        true_label = labels[i].item()
        
        heatmap, logits, pred_label = grad_cam(input_tensor)
        
        # Interpolate heatmap to match input size
        # Heatmap: (1, 1, Feature_Length) -> (1, 1, Input_Length)
        heatmap_upsampled = F.interpolate(heatmap, size=input_tensor.shape[2], mode='linear', align_corners=False)
        heatmap_np = heatmap_upsampled.squeeze().cpu().detach().numpy()
        
        # Input signal
        signal = input_tensor.squeeze().cpu().detach().numpy()
        # If multi-channel, take channel 0. Usually ECG is 1 channel here or 12.
        # Check shape
        if signal.ndim > 1:
             # take first lead if multiple
             signal = signal[0]
             
        plt.figure(figsize=(12, 4))
        
        # Plot Signal
        plt.plot(signal, 'k', label='ECG Signal', linewidth=1)
        
        # Overlay Heatmap
        # Use imshow extent or just scatter/fill?
        # Standard: Color the line or background
        
        # Strategy: Scatter plot with color mapped to heatmap
        t = np.arange(len(signal))
        plt.scatter(t, signal, c=heatmap_np, cmap='jet', s=20, label='Importance (Grad-CAM)')
        
        plt.colorbar(label='Relevance')
        plt.title(f"True: {true_label} | Pred: {pred_label} (Grad-CAM)")
        plt.legend()
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, f"gradcam_sample_{i}_pred{pred_label}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Saved explanation to {save_path}")
        count += 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--dataset", type=str, default="ptb", help="Dataset name")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load config and model
    dataset_class = get_dataset_class(args.dataset)
    hparams_class = get_hparams_class("supervised")
    hparams = hparams_class.train_params
    configs = dataset_class()
    
    # Recreate model structure
    model = ecgTransForm(configs=configs, hparams=hparams)
    
    # Load weights
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    
    # Load Data (Test set)
    # Use DataGenerator from dataloader
    from dataloader import data_generator
    _, _, test_dl, _ = data_generator(os.getcwd(), args.dataset, hparams)
    
    # Visualize
    visualize_explanation(model, test_dl, device, save_dir=f"explanations_{args.dataset}")
