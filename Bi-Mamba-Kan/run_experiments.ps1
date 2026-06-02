# Run all KAN experiments sequentially

# 1. PTB Dataset
Write-Host "Starting PTB Training (KAN)..."
python main.py --dataset ptb --experiment_description KAN_Experiments --run_description ptb_kan --seed_id 0 --num_epochs 150

# 2. MIT-BIH Dataset
Write-Host "Starting MIT-BIH Training (KAN)..."
python main.py --dataset mit_optimized --experiment_description KAN_Experiments --run_description mit_kan --seed_id 0 --num_epochs 100

# 3. INCART Dataset
Write-Host "Starting INCART Training (KAN)..."
python main.py --dataset incart_real_balanced --experiment_description KAN_Experiments --run_description incart_kan --seed_id 0 --num_epochs 100

Write-Host "All experiments completed. Check 'experiments_logs/KAN_Experiments' for results and explanations."
