import os
import glob
import time
import subprocess

def get_gpu_info():
    try:
        res = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], encoding='utf-8')
        return res.strip()
    except:
        return "N/A"

def get_latest_log():
    logs = glob.glob("experiments_logs/**/*.log", recursive=True)
    if not logs:
        return None
    latest = max(logs, key=os.path.getmtime)
    return latest

def check_training_health():
    print("--- Training Health Diagnostic ---")
    gpu = get_gpu_info()
    print(f"GPU (Util, Used, Total): {gpu}")
    
    log_path = get_latest_log()
    if log_path:
        print(f"Latest Log: {log_path}")
        print(f"Last Modified: {time.ctime(os.path.getmtime(log_path))}")
        print(f"Log Size: {os.path.getsize(log_path)} bytes")
        with open(log_path, 'r') as f:
            lines = f.readlines()
            tail = lines[-20:] if lines else []
            print("--- Log Tail ---")
            for l in tail:
                print(l.strip())
    
    ckpt_paths = glob.glob("experiments_logs/**/checkpoint_last.pt", recursive=True)
    if ckpt_paths:
        latest_ckpt = max(ckpt_paths, key=os.path.getmtime)
        print(f"Latest Checkpoint: {latest_ckpt}")
        print(f"Last Modified: {time.ctime(os.path.getmtime(latest_ckpt))}")
    
    print("----------------------------------")

if __name__ == "__main__":
    check_training_health()
