# Run Completion Training for ECG Project
# Goal: Train all models to 200 epochs (Resume if possible, else Start New)

$experiment_name = "FullTraining_Completion"
$num_epochs = 200

Write-Host "========================================================"
Write-Host "STARTING COMPLETION TRAINING (OPTIMIZED - FIXED PATHS)"
Write-Host "Target Epochs: $num_epochs"
Write-Host "Experiment: $experiment_name"
Write-Host "========================================================"

# 1. MIT-BIH
$mit_resume_folder = "mit_resume_optimized_12_44"
$mit_resume_path = "experiments_logs\FullTraining_Completion\$mit_resume_folder"
$mit_resume_ckpt = "$mit_resume_path\checkpoint_last.pt"

if (Test-Path $mit_resume_ckpt) {
    Write-Host "`n[1/3] RESUMING MIT-BIH (mit_optimized) from LATEST VERIFIED CHECKPOINT: $mit_resume_ckpt"
    python main.py --dataset mit_optimized --experiment_description $experiment_name --run_description $mit_resume_folder --num_epochs $num_epochs --resume --seed_id 0 
} else {
    Write-Host "`n[1/3] WARNING: No recent MIT checkpoint found. Starting Fresh."
    python main.py --dataset mit_optimized --experiment_description $experiment_name --run_description mit_fresh_optimized --num_epochs $num_epochs --seed_id 0 
}

# 2. INCART (Resume from epoch 54 checkpoint)
# Note: Checkpoint is in the RUN directory
$inc_ckpt = "experiments_logs\Exp8\incart_seed1_01_05\checkpoint_last.pt"
if (Test-Path $inc_ckpt) {
    Write-Host "`n[2/3] RESUMING INCART (incart_real_balanced) from $inc_ckpt (FP32 MODE)"
    python main.py --dataset incart_real_balanced --experiment_description $experiment_name --run_description incart_resume_fp32 --num_epochs $num_epochs --transfer_from $inc_ckpt --seed_id 1
} else {
    Write-Host "`n[2/3] WARNING: INCART checkpoint not found. Starting Fresh."
    python main.py --dataset incart_real_balanced --experiment_description $experiment_name --run_description incart_fresh --num_epochs $num_epochs --seed_id 1
}

# 3. Arrhythmia (Start Fresh - No previous run)
Write-Host "`n[3/3] STARTING ARRHYTHMIA (ecg_arrhythmia_balanced)"
python main.py --dataset ecg_arrhythmia_balanced --experiment_description $experiment_name --run_description arrhythmia_new --num_epochs $num_epochs --seed_id 0 --use_amp

Write-Host "`n========================================================"
Write-Host "ALL TRAININGS COMPLETED"
Write-Host "========================================================"
