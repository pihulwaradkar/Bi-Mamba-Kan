# Run All ECG Classification Trainings sequentially to Max Epochs

$dataset_list = @("ptb", "mit_optimized", "incart_real_balanced", "ecg_arrhythmia_balanced")
$experiment_description = "FullTraining_Final"
$num_epochs = 200

foreach ($dataset in $dataset_list) {
    Write-Host "----------------------------------------------------"
    Write-Host "STARTING TRAINING: $dataset"
    Write-Host "----------------------------------------------------"
    
    $run_description = "${dataset}_run_final"
    python main.py --dataset $dataset --experiment_description $experiment_description --run_description $run_description --seed_id 0 --num_epochs $num_epochs
    
    Write-Host "COMPLETED TRAINING: $dataset"
    Write-Host "----------------------------------------------------"
}

Write-Host "ALL TRAININGS COMPLETED SUCCESSFULLY."
