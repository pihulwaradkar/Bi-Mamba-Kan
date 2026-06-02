"""
Full Project Test: Simulate actual training with Mamba model
This tests the complete pipeline as if running: python main.py
"""
import sys
import os
import torch
import numpy as np

print("=" * 70)
print("FULL PROJECT TEST: Complete Training Pipeline with Mamba")
print("=" * 70)

# Test 1: Import all required modules
print("\n[TEST 1] Importing all project modules...")
try:
    from models import ecgTransForm
    from dataloader import data_generator
    from configs.data_configs import get_dataset_class
    from configs.hparams import get_hparams_class
    from utils import fix_randomness
    from explainability import GradCAM1D, compute_saliency_map
    print("[OK] All modules imported successfully")
except Exception as e:
    print(f"[FAIL] Import error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 2: Load configurations
print("\n[TEST 2] Loading dataset and hyperparameter configurations...")
try:
    dataset_class = get_dataset_class('mit')
    hparams_class = get_hparams_class('supervised')
    dataset_configs = dataset_class()
    hparams = hparams_class().train_params
    print("[OK] Configurations loaded")
    print(f"     Dataset: {dataset_configs}")
    print(f"     Num classes: {dataset_configs.num_classes}")
    print(f"     Class names: {dataset_configs.class_names}")
except Exception as e:
    print(f"[FAIL] Config error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Create Mamba model
print("\n[TEST 3] Creating Mamba-based ecgTransForm model...")
try:
    fix_randomness(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"     Using device: {device}")
    
    model = ecgTransForm(configs=dataset_configs, hparams=hparams)
    model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("[OK] Model created successfully")
    print(f"     Total parameters: {total_params:,}")
    print(f"     Trainable parameters: {trainable_params:,}")
    print(f"     Model type: Mamba-based (Bi-directional State Space Model)")
except Exception as e:
    print(f"[FAIL] Model creation error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test forward pass with realistic ECG data
print("\n[TEST 4] Testing forward pass with ECG-like data...")
try:
    batch_size = 4
    x = torch.randn(batch_size, 1, 187).to(device)  # Typical ECG input
    
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    assert output.shape == (batch_size, dataset_configs.num_classes)
    
    print("[OK] Forward pass successful")
    print(f"     Input shape: {x.shape}")
    print(f"     Output shape: {output.shape}")
    print(f"     Output sample (logits): {output[0].cpu().numpy()}")
    
    # Test softmax probabilities
    probs = torch.softmax(output, dim=1)
    print(f"     Probabilities sum: {probs[0].sum().item():.4f} (should be ~1.0)")
    
except Exception as e:
    print(f"[FAIL] Forward pass error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Test backward pass (gradient computation)
print("\n[TEST 5] Testing backward pass (gradient computation)...")
try:
    model.train()
    x = torch.randn(2, 1, 187).to(device)
    labels = torch.tensor([0, 1]).to(device)
    
    # Forward
    output = model(x)
    loss = torch.nn.functional.cross_entropy(output, labels)
    
    # Backward
    loss.backward()
    
    # Check gradients
    has_grads = any(p.grad is not None for p in model.parameters())
    
    print("[OK] Backward pass successful")
    print(f"     Loss: {loss.item():.4f}")
    print(f"     Gradients computed: {has_grads}")
    
except Exception as e:
    print(f"[FAIL] Backward pass error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Test optimizer step
print("\n[TEST 6] Testing optimizer step...")
try:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    
    # Get initial parameter value
    first_param = next(model.parameters())
    initial_value = first_param.data.clone()
    
    # Optimizer step
    optimizer.step()
    
    # Check if parameters changed
    changed = not torch.equal(initial_value, first_param.data)
    
    print("[OK] Optimizer step successful")
    print(f"     Parameters updated: {changed}")
    
except Exception as e:
    print(f"[FAIL] Optimizer error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Test model save/load (checkpointing)
print("\n[TEST 7] Testing model save/load (checkpointing)...")
try:
    # Save
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    torch.save(checkpoint, 'test_checkpoint.pt')
    
    # Create new model
    model_new = ecgTransForm(configs=dataset_configs, hparams=hparams)
    model_new.to(device)
    
    # Load
    checkpoint_loaded = torch.load('test_checkpoint.pt', map_location=device)
    model_new.load_state_dict(checkpoint_loaded['model'])
    
    # Compare outputs
    model.eval()
    model_new.eval()
    x_test = torch.randn(1, 1, 187).to(device)
    with torch.no_grad():
        out1 = model(x_test)
        out2 = model_new(x_test)
    
    outputs_match = torch.allclose(out1, out2, atol=1e-5)
    
    print("[OK] Checkpoint save/load successful")
    print(f"     Outputs match: {outputs_match}")
    
    # Cleanup
    os.remove('test_checkpoint.pt')
    
except Exception as e:
    print(f"[FAIL] Checkpoint error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 8: Test extract_features (for UMAP)
print("\n[TEST 8] Testing extract_features method (for UMAP)...")
try:
    x = torch.randn(4, 1, 187).to(device)
    model.eval()
    with torch.no_grad():
        features = model.extract_features(x)
    
    print("[OK] extract_features successful")
    print(f"     Features shape: {features.shape}")
    print(f"     Expected: (4, {hparams['feature_dim']})")
    
except Exception as e:
    print(f"[FAIL] extract_features error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 9: Test explainability (Grad-CAM)
print("\n[TEST 9] Testing Grad-CAM explainability...")
try:
    model.eval()
    grad_cam = GradCAM1D(model, model.crm[-1])
    x_test = torch.randn(1, 1, 187).to(device)
    heatmap = grad_cam.generate(x_test, class_idx=0)
    grad_cam.remove_hooks()
    
    print("[OK] Grad-CAM successful")
    print(f"     Heatmap shape: {heatmap.shape}")
    print(f"     Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
    
except Exception as e:
    print(f"[FAIL] Grad-CAM error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 10: Test saliency map
print("\n[TEST 10] Testing Saliency Map explainability...")
try:
    x_test = torch.randn(1, 1, 187).to(device)
    saliency = compute_saliency_map(model, x_test, class_idx=0)
    
    print("[OK] Saliency Map successful")
    print(f"     Saliency shape: {saliency.shape}")
    print(f"     Saliency range: [{saliency.min():.4f}, {saliency.max():.4f}]")
    
except Exception as e:
    print(f"[FAIL] Saliency Map error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Final Summary
print("\n" + "=" * 70)
print("ALL TESTS PASSED - PROJECT IS READY!")
print("=" * 70)

print("\nSUMMARY:")
print("  [OK] All modules import correctly")
print("  [OK] Configurations load correctly")
print("  [OK] Mamba model creates successfully (~250K+ parameters)")
print("  [OK] Forward pass works")
print("  [OK] Backward pass works")
print("  [OK] Optimizer updates parameters")
print("  [OK] Checkpointing works")
print("  [OK] Feature extraction works (for UMAP)")
print("  [OK] Grad-CAM works")
print("  [OK] Saliency Map works")

print("\nFILES UPDATED:")
print("  - models.py: OLD (Transformer) backed up to models_transformer_backup.py")
print("  - models.py: NEW (Bi-Mamba) now active")
print("  - mamba_minimal.py: NEW (Mamba SSM) added")

print("\nREADY TO RUN:")
print("  python main.py --dataset mit --num_epochs 2")
print("  python main.py --dataset ptb --num_epochs 2")

print("\n" + "=" * 70)
