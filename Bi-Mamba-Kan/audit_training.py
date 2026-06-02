import os
import glob
import re
from datetime import datetime

def parse_log(log_path):
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Extract Epochs, Losses, Train Acc/F1, Val Acc/F1
    epoch_blocks = content.split('-------------------------------------')
    data = []
    
    for block in epoch_blocks:
        epoch_match = re.search(r'\[Epoch : (\d+)/200\]', block)
        if not epoch_match: continue
        
        epoch = int(epoch_match.group(1))
        # Total_loss      : 0.0450
        loss_match = re.search(r'Total_loss\s+:\s+([\d\.]+)', block)
        # TRAIN: Acc:98.9641       F1:94.1456
        train_match = re.search(r'TRAIN: Acc:([\d\.]+)\s+F1:([\d\.]+)', block)
        # VAL  : Acc:98.9641       F1:94.1456
        val_match = re.search(r'VAL\s+: Acc:([\d\.]+)\s+F1:([\d\.]+)', block)
        
        if loss_match and train_match and val_match:
            data.append({
                'epoch': epoch,
                'loss': float(loss_match.group(1)),
                'train_acc': float(train_match.group(1)),
                'train_f1': float(train_match.group(1)),
                'val_acc': float(val_match.group(1)),
                'val_f1': float(val_match.group(2))
            })
    return data

def get_latest_log():
    logs = glob.glob("experiments_logs/FullTraining_Completion/**/*.log", recursive=True)
    if not logs: return None
    latest = max(logs, key=os.path.getmtime)
    return latest

def main():
    log_path = get_latest_log()
    if not log_path:
        print("No log file found.")
        return
    
    print(f"Analyzing Log: {log_path}")
    data = parse_log(log_path)
    
    if not data:
        print("No epoch data found in log.")
        return
    
    current_epoch = data[-1]['epoch']
    print(f"Current Epoch: {current_epoch} / 200")
    
    # Trend Analysis
    first_5 = data[:5]
    latest_5 = data[-5:]
    
    if first_5:
        avg_first_loss = sum(e['loss'] for e in first_5) / len(first_5)
        avg_first_val_f1 = sum(e['val_f1'] for e in first_5) / len(first_5)
        print(f"First 5 Average - Loss: {avg_first_loss:.4f}, Val F1: {avg_first_val_f1:.4f}")
    
    if latest_5:
        avg_latest_loss = sum(e['loss'] for e in latest_5) / len(latest_5)
        avg_latest_val_f1 = sum(e['val_f1'] for e in latest_5) / len(latest_5)
        print(f"Latest 5 Average - Loss: {avg_latest_loss:.4f}, Val F1: {avg_latest_val_f1:.4f}")
    
    best_val_f1 = max(e['val_f1'] for e in data)
    print(f"Best Val F1: {best_val_f1:.4f}")
    
    # Convergence Check
    loss_trend = "Decreasing" if len(data) > 1 and data[-1]['loss'] < data[0]['loss'] else "Stable/Increasing"
    print(f"Loss Trend: {loss_trend}")

if __name__ == "__main__":
    main()
