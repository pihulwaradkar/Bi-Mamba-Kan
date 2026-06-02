"""
5-Seed Ensemble Evaluation with Advanced TTA
Combines 5 models with 8-view TTA and confidence-based voting
"""
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
from dataloader import data_generator
from models import ecgTransForm
from configs.data_configs import get_dataset_class
import argparse
import os

def apply_tta(model, sample, device):
    """Apply 8-view Test Time Augmentation"""
    augmentations = [
        lambda x: x,  # Original
        lambda x: x + torch.randn_like(x) * 0.03,  # Noise 1
        lambda x: x + torch.randn_like(x) * 0.07,  # Noise 2
        lambda x: x * 0.85,  # Scale down 1
        lambda x: x * 0.95,  # Scale down 2
        lambda x: x * 1.05,  # Scale up 1
        lambda x: x * 1.15,  # Scale up 2
        lambda x: torch.roll(x, shifts=int(x.shape[-1] * 0.05), dims=-1),  # Time shift
    ]
    
    predictions = []
    for aug in augmentations:
        aug_sample = aug(sample.clone())
        with torch.no_grad():
            output = model(aug_sample.to(device))
            predictions.append(torch.softmax(output, dim=1).cpu().numpy())
    
    # Average predictions across augmentations
    return np.mean(predictions, axis=0)

def ensemble_predict(models, sample, device, confidence_threshold=0.95):
    """
    Ensemble prediction with confidence-based voting
    """
    all_predictions = []
    
    for model in models:
        model.eval()
        tta_pred = apply_tta(model, sample, device)
        all_predictions.append(tta_pred)
    
    # Stack predictions: (num_models, batch_size, num_classes)
    all_predictions = np.array(all_predictions)
    
    # Weighted average (equal weights for now, can be tuned based on validation F1)
    ensemble_pred = np.mean(all_predictions, axis=0)
    
    # Get class with highest probability
    pred_class = np.argmax(ensemble_pred, axis=1)
    max_prob = np.max(ensemble_pred, axis=1)
    
    return pred_class, max_prob

def evaluate_ensemble(dataset_name, seed_ids, experiment_name="Exp6", run_description="incart_balanced"):
    """
    Evaluate ensemble of models with TTA
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load dataset config
    dataset_class = get_dataset_class(dataset_name)
    dataset_configs = dataset_class()
    # Load test data
    from configs.hparams import get_hparams_class
    hparams_class = get_hparams_class(dataset_name)
    hparams = hparams_class().train_params
    hparams['batch_size'] = 32 # Reduce batch size to avoid OOM/stalling
    print(f"Using batch size: {hparams['batch_size']}", flush=True)
    hparams['batch_size'] = 32 # Reduce batch size to avoid OOM/stalling
    print(f"Using batch size: {hparams['batch_size']}", flush=True)
    
    _, _, test_dl, _ = data_generator(
        "data", 
        dataset_name, 
        hparams
    )
    
    # Hardcoded paths for this specific experiment
    exp_dir = os.path.join(os.getcwd(), "experiments_logs", "Exp6")
    
    seed_paths = {
        0: [
            os.path.join(exp_dir, "incart_balanced_opt_16_12"),
        ],
        1: [
            os.path.join(exp_dir, "incart_balanced_opt_16_27"),
        ],
        2: [
            os.path.join(exp_dir, "incart_balanced_opt_16_30"),
        ],
        3: [
            os.path.join(exp_dir, "incart_balanced_combined_20_27"),
        ],
        4: [] # No valid checkpoint found for seed 4
    }

    # Load all models
    models = []
    for seed_id in seed_ids:
        chk_path = None
        potential_paths = seed_paths.get(seed_id, [])
        
        for p in potential_paths:
            cp = os.path.join(p, "checkpoint_best.pt")
            if os.path.exists(cp):
                chk_path = cp
                break
        
        if chk_path:
            print(f"Loading seed {seed_id} from {chk_path}")
            model = ecgTransForm(configs=dataset_configs, hparams=hparams)
            checkpoint = torch.load(chk_path, map_location=device)
            model.load_state_dict(checkpoint["model"])
            model.to(device)
            model.eval()
            models.append(model)
        else:
            print(f"Warning: No checkpoint found for seed {seed_id}")
            
    print(f"\\nEvaluating ensemble of {len(models)} models with 8-view TTA...", flush=True)
    
    # Evaluate
    all_preds = []
    all_labels = []
    all_confidences = []
    
    for batch_idx, batch in enumerate(test_dl):
        if batch_idx % 10 == 0:
            print(f"Starting batch {batch_idx}...", flush=True)
        data = batch['samples'].float().to(device)
        labels = batch['labels'].long().to(device)
        batch_preds = []
        batch_confs = []
        
        for i in range(data.shape[0]):
            sample = data[i:i+1]
            pred, conf = ensemble_predict(models, sample, device)
            batch_preds.append(pred[0])
            batch_confs.append(conf[0])
        
        all_preds.extend(batch_preds)
        all_labels.extend(labels.cpu().numpy())
        all_confidences.extend(batch_confs)
        
        if (batch_idx + 1) % 10 == 0:
            print(f"Processed {(batch_idx + 1) * hparams['batch_size']} samples...")
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100
    f1 = f1_score(all_labels, all_preds, average='macro') * 100
    
    print(f"\n{'='*60}")
    print(f"ENSEMBLE RESULTS ({len(models)} seeds + 8-view TTA)")
    print(f"{'='*60}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"F1-Score: {f1:.2f}%")
    print(f"Avg Confidence: {np.mean(all_confidences):.4f}")
    print(f"\nPer-Class Report:")
    print(classification_report(all_labels, all_preds, 
                                target_names=dataset_configs.class_names,
                                digits=4))
    
    return accuracy, f1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='incart_real_balanced')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--experiment', type=str, default='Exp6')
    parser.add_argument('--run_desc', type=str, default='incart_balanced')
    args = parser.parse_args()
    
    evaluate_ensemble(args.dataset, args.seeds, args.experiment, args.run_desc)
