import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import os
import argparse
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from configs.data_configs import get_dataset_class
from configs.hparams import get_hparams_class
from models import ecgTransForm
from dataloader import data_generator
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

def load_model(checkpoint_path, dataset_configs, hparams, device):
    model = ecgTransForm(configs=dataset_configs, hparams=hparams)
    
    # Load checkpoint
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint keys
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    # Handle DataParallel keys
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model

def evaluate_ensemble(checkpoints, dataset_name, device, batch_size=32):
    print(f"Evaluating Ensemble of {len(checkpoints)} models on {dataset_name}...")
    
    # Get configs
    dataset_configs = get_dataset_class(dataset_name)()
    hparams = get_hparams_class(dataset_name)()
    
    # Load data
    # Note: data_generator expects the folder name, which usually matches dataset_name
    # But for incart_real_balanced, the folder is 'incart_real_balanced' (if I created it) or 'incart_real'
    # I need to check where the data is.
    # For now assuming dataset_name maps to folder name or handled by data_generator logic
    
    # Fix for data path: data_generator uses dataset_name as folder name
    # If dataset_name is 'incart_real_balanced', it looks in 'data/incart_real_balanced'
    # If that doesn't exist, we might need to point to 'incart_real'
    
    data_folder = dataset_name
    if 'incart_real' in dataset_name and not os.path.exists(os.path.join('data', dataset_name)):
        if os.path.exists(os.path.join('data', 'incart_real')):
            print(f"Redirecting data path from {dataset_name} to incart_real")
            data_folder = 'incart_real'
            
    train_loader, val_loader, test_loader, class_weights = data_generator(
        'data', data_folder, hparams.train_params
    )
    
    # Load all models
    models = []
    for ckpt in checkpoints:
        print(f"Loading {ckpt}...")
        try:
            model = load_model(ckpt, dataset_configs, hparams, device)
            models.append(model)
        except Exception as e:
            print(f"Error loading {ckpt}: {e}")
            
    if not models:
        print("No models loaded!")
        return

    # Evaluation loop
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            # Unpack batch
            if isinstance(batch, dict):
                data = batch['samples']
                target = batch['labels']
            else:
                data, target = batch
                
            data = data.to(device)
            target = target.to(device)
            
            # Ensemble prediction
            ensemble_probs = torch.zeros((data.size(0), dataset_configs.num_classes)).to(device)
            
            for model in models:
                output = model(data)
                probs = F.softmax(output, dim=1)
                ensemble_probs += probs
                
            # Average probabilities
            ensemble_probs /= len(models)
            preds = torch.argmax(ensemble_probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
    # Calculate metrics
    acc = accuracy_score(all_targets, all_preds)
    f1_macro = f1_score(all_targets, all_preds, average='macro')
    f1_weighted = f1_score(all_targets, all_preds, average='weighted')
    
    print("\n=== Ensemble Results ===")
    print(f"Accuracy: {acc*100:.4f}%")
    print(f"F1-Score (Macro): {f1_macro*100:.4f}%")
    print(f"F1-Score (Weighted): {f1_weighted*100:.4f}%")
    
    print("\nClassification Report:")
    print(classification_report(all_targets, all_preds, target_names=dataset_configs.class_names, digits=4))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_targets, all_preds))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, help='Dataset name')
    parser.add_argument('--checkpoints', nargs='+', required=True, help='List of checkpoint paths')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    evaluate_ensemble(args.checkpoints, args.dataset, args.device)
