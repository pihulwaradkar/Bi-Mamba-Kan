import torch
import sys
import os

checkpoint_path = r"c:\Users\PRATHIK K\OneDrive\Documents\ECGTransForm_running_updated\ECGTransForm_running\ECGTransForm-main\experiments_logs\FullTraining_Completion\mit_resume_optimized_12_44\checkpoint_last.pt"

if not os.path.exists(checkpoint_path):
    print(f"Error: {checkpoint_path} not found.")
    sys.exit(1)

try:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    print(f"Checkpoint loaded successfully.")
    print(f"Keys: {list(checkpoint.keys())}")
    
    epoch = checkpoint.get('epoch', 'Not found')
    print(f"Saved Epoch: {epoch}")
    
    needed_keys = ['model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict']
    for key in needed_keys:
        if key in checkpoint:
            print(f"Found {key}")
        else:
            print(f"MISSING {key}")
            
    if 'scaler_state_dict' in checkpoint:
        print("Found scaler_state_dict (AMP used)")
    else:
        print("scaler_state_dict not found (AMP might not have been used)")

except Exception as e:
    print(f"Error loading checkpoint: {e}")
