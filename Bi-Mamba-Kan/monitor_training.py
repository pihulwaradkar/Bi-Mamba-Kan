"""
Monitor training completion and automatically start next dataset training
"""
import os
import time
import subprocess
import sys

def check_training_complete(exp_dir):
    """Check if training completed by looking for checkpoint files and completion markers"""
    checkpoint_best = os.path.join(exp_dir, "checkpoint_best.pt")
    checkpoint_last = os.path.join(exp_dir, "checkpoint_last.pt")
    
    return os.path.exists(checkpoint_best) and os.path.exists(checkpoint_last)

def find_latest_run_dir(base_dir):
    """Find the most recent run directory"""
    if not os.path.exists(base_dir):
        return None
    
    runs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    if not runs:
        return None
    
    # Sort by modification time
    runs_with_time = [(r, os.path.getmtime(os.path.join(base_dir, r))) for r in runs]
    runs_with_time.sort(key=lambda x: x[1], reverse=True)
    
    return os.path.join(base_dir, runs_with_time[0][0])

def main():
    base_path = r"C:\Users\PRATHIK K\OneDrive\Documents\ECGTransForm_running_updated\ECGTransForm_running\ECGTransForm-main"
    
    # Training configurations
    datasets = [
        {"name": "mit_optimized", "desc": "mit_200ep"},
        {"name": "ptb", "desc": "ptb_200ep"},
        {"name": "incart_real_balanced", "desc": "incart_200ep"}
    ]
    
    for i, dataset in enumerate(datasets):
        print(f"\n{'='*60}")
        print(f"Dataset {i+1}/3: {dataset['name']}")
        print(f"{'='*60}\n")
        
        # Check if this dataset is already training or completed
        exp_dir = os.path.join(base_path, "experiments_logs", "MaxEpoch")
        
        if i == 0:
            # First dataset (MIT) is already running, just monitor
            print("MIT-BIH training already in progress. Monitoring...")
            
            while True:
                latest_run = find_latest_run_dir(exp_dir)
                if latest_run and check_training_complete(latest_run):
                    print(f"✓ MIT-BIH training completed! Results in: {latest_run}")
                    break
                
                print("Still training... checking again in 5 minutes")
                time.sleep(300)  # Check every 5 minutes
        else:
            # Start training for subsequent datasets
            cmd = [
                "python", "main.py",
                "--dataset", dataset["name"],
                "--experiment_description", "MaxEpoch",
                "--run_description", dataset["desc"],
                "--seed_id", "0",
                "--num_epochs", "200"
            ]
            
            print(f"Starting training: {' '.join(cmd)}")
            
            # Run training
            process = subprocess.Popen(cmd, cwd=base_path)
            
            # Wait for completion
            process.wait()
            
            print(f"✓ {dataset['name']} training completed!")
    
    print("\n" + "="*60)
    print("ALL TRAINING COMPLETED!")
    print("="*60)
    print("\nResults saved in: experiments_logs/MaxEpoch/")

if __name__ == "__main__":
    main()
