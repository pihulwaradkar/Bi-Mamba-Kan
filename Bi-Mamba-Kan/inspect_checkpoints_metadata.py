import torch
import os

files = [
    r"experiments_logs/FullTraining_Completion/mit_resume_optimized_12_44/checkpoint_last.pt",
    r"experiments_logs/FullTraining_Completion/mit_resume_optimized_12_44/checkpoint_best.pt",
    r"experiments_logs/FullTraining_Completion/incart_resume_fp32_05_08/checkpoint_last.pt",
    r"experiments_logs/FullTraining_Completion/incart_resume_fp32_05_08/checkpoint_best.pt"
]

for f in files:
    if os.path.exists(f):
        # Load only metadata if possible, but torch.load onto CPU is standard
        try:
            checkpoint = torch.load(f, map_location="cpu", weights_only=True)
            print(f"File: {os.path.basename(f)}")
            print(f"Keys: {list(checkpoint.keys())}")
            print(f"Size: {os.path.getsize(f) / (1024*1024):.2f} MB")
            print("-" * 30)
        except Exception as e:
            # If weights_only failed because it's an older format, try regular load briefly on CPU
             try:
                checkpoint = torch.load(f, map_location="cpu")
                print(f"File (Full Load): {os.path.basename(f)}")
                print(f"Keys: {list(checkpoint.keys())}")
                print("-" * 30)
             except Exception as e2:
                print(f"Error loading {f}: {e2}")
    else:
        print(f"File not found: {f}")
