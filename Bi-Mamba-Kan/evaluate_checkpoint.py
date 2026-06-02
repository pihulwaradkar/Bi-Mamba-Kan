import torch
import os
import argparse
import numpy as np
from torch.utils.data import DataLoader
from models import ecgTransForm
from dataloader import data_generator
from configs.data_configs import get_dataset_class
from configs.hparams import get_hparams_class
from sklearn.metrics import classification_report, f1_score, accuracy_score

def evaluate_checkpoint(checkpoint_path, dataset_name, device='cuda'):
    print(f"Evaluating checkpoint: {checkpoint_path}")
    print(f"Dataset: {dataset_name}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Get configs
    dataset_configs = get_dataset_class(dataset_name)()
    hparams = get_hparams_class(dataset_name)()
    
    # Load data
    print("Loading data...")
    # data_generator expects (root_dir, dataset_folder_name, hparams)
    # We assume dataset_name matches the folder name in data/
    train_dl, val_dl, test_dl, _ = data_generator(r'data', dataset_name, hparams.train_params)
    
    # Initialize model
    model = ecgTransForm(configs=dataset_configs, hparams=hparams)
    
    # Load weights
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    elif 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Error: Could not find model state dict in checkpoint")
        return
        
    model.to(device)
    model.eval()
    
    # Evaluate
    print("Running evaluation...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_dl):
            if isinstance(batch, dict):
                data = batch['samples']
                labels = batch['labels']
            else:
                data, labels = batch
                
            data, labels = data.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(data)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    print("\n" + "="*50)
    print(f"RESULTS for {dataset_name}")
    print("="*50)
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"F1-Score: {f1*100:.2f}%")
    print("-" * 50)
    print(classification_report(all_labels, all_preds, target_names=dataset_configs.class_names, digits=4))
    print("="*50)
    
    return acc, f1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--dataset', type=str, required=True, help='Dataset name')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()
    
    evaluate_checkpoint(args.checkpoint, args.dataset, args.device)
