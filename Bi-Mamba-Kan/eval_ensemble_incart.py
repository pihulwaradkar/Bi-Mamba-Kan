import os
import torch
import torch.nn.functional as F
import numpy as np
from models import ecgTransForm
from dataloader import data_generator
from configs.data_configs import get_dataset_class
from configs.hparams import get_hparams_class
from utils import to_device, _calc_metrics

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Dataset configs
dataset_class = get_dataset_class("incart_real_large")
hparams_class = get_hparams_class("supervised")
dataset_configs = dataset_class()
hparams = hparams_class().train_params

# Load data
print("Loading data...")
train_dl, val_dl, test_dl, cw_dict = data_generator("data", "incart_real_large", hparams)

# Load models
models = []
seeds = [0, 1]
base_path = "experiments_logs/Exp5/incart_opt_final"

for seed in seeds:
    checkpoint_path = os.path.join(base_path, f"_seed_{seed}", "checkpoint_best.pt")
    if os.path.exists(checkpoint_path):
        print(f"Loading model for seed {seed} from {checkpoint_path}")
        model = ecgTransForm(configs=dataset_configs, hparams=hparams)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        model.eval()
        models.append(model)
    else:
        print(f"Error: Checkpoint not found at {checkpoint_path}")

if not models:
    print("No models loaded for ensemble.")
    exit(1)

print(f"\nEnsembling {len(models)} models with TTA...")
# Weights: Give slightly more weight to Seed 1 (better validation F1: 80.88% vs 74.26%)
weights = [0.4, 0.6] if len(models) == 2 else [1.0/len(models)] * len(models)

pred_labels = np.array([])
true_labels = np.array([])

with torch.no_grad():
    for batches in test_dl:
        batches = to_device(batches, device)
        data = batches['samples'].float()
        labels = batches['labels'].long()

        avg_probs = None
        for i, model in enumerate(models):
            # Original
            logits = model(data)
            probs = F.softmax(logits, dim=1)
            
            # TTA: Augmentation 1 - Noise
            noise = torch.randn_like(data) * 0.05
            logits_noise = model(data + noise)
            probs += F.softmax(logits_noise, dim=1)

            # TTA: Augmentation 2 - Scale (0.9)
            logits_scale1 = model(data * 0.9)
            probs += F.softmax(logits_scale1, dim=1)

            # TTA: Augmentation 3 - Scale (1.1)
            logits_scale2 = model(data * 1.1)
            probs += F.softmax(logits_scale2, dim=1)
            
            # Average the 4 views for this model
            probs /= 4.0
            
            # Apply model weight
            w = weights[i]
            if avg_probs is None:
                avg_probs = probs * w
            else:
                avg_probs += probs * w
        
        pred = avg_probs.argmax(dim=1)
        pred_labels = np.append(pred_labels, pred.cpu().numpy())
        true_labels = np.append(true_labels, labels.data.cpu().numpy())

# Calculate metrics
ens_acc, ens_f1 = _calc_metrics(pred_labels, true_labels, dataset_configs.class_names)
print(f'\n=== INCART Ensemble Results (2 Seeds + TTA) ===')
print(f'Accuracy: {ens_acc:.4f}%')
print(f'F1-Score: {ens_f1:.4f}%')
