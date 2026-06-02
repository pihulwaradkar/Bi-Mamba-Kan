"""
Integration Test: Test if new Mamba models work with existing trainer
This simulates what happens when you run python main.py
"""
import sys
import os
import torch

print("=" * 70)
print("INTEGRATION TEST: Mamba with Existing Training Pipeline")
print("=" * 70)

# Test 1: Check if models can be imported from CODE folder
print("\n[TEST 1] Testing imports from CODE folder...")
try:
    sys.path.insert(0, 'CODE')
    from mamba_minimal import RMSNorm, MambaBlock
    from models import ecgTransForm as MambaModel
    from explainability import GradCAM1D, compute_saliency_map
    print("[OK] All imports from CODE folder successful")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 2: Check if models can be imported from main directory (current setup)
print("\n[TEST 2] Testing imports from main directory (current trainer setup)...")
try:
    sys.path.insert(0, '.')
    # This will import the OLD models.py from main directory
    import models as main_models
    import explainability as main_explainability
    print("[OK] Imports from main directory successful")
    print(f"     Main models.py location: {main_models.__file__}")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()

# Test 3: Create a mock config to test model instantiation
print("\n[TEST 3] Testing model instantiation with trainer-like config...")
try:
    class MockConfig:
        input_channels = 1
        mid_channels = 32
        final_out_channels = 64
        trans_dim = 64
        num_heads = 4
        num_classes = 5
        stride = 1
        dropout = 0.1
    
    hparams = {"feature_dim": 64}
    
    # Test with Mamba model from CODE folder
    model_mamba = MambaModel(MockConfig(), hparams)
    print("[OK] Mamba model created successfully")
    print(f"     Parameters: {sum(p.numel() for p in model_mamba.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(2, 1, 187)
    out = model_mamba(x)
    print(f"[OK] Forward pass: {x.shape} -> {out.shape}")
    
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Check compatibility with trainer expectations
print("\n[TEST 4] Testing trainer compatibility...")
try:
    # Test extract_features (used for UMAP)
    features = model_mamba.extract_features(x)
    print(f"[OK] extract_features works: {features.shape}")
    
    # Test state_dict (used for checkpointing)
    state = model_mamba.state_dict()
    print(f"[OK] state_dict has {len(state)} keys")
    
    # Test loading state_dict
    model_mamba.load_state_dict(state)
    print("[OK] load_state_dict works")
    
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Check if explainability works with trainer
print("\n[TEST 5] Testing explainability integration...")
try:
    model_mamba.eval()
    grad_cam = GradCAM1D(model_mamba, model_mamba.crm[-1])
    x_test = torch.randn(1, 1, 187)
    heatmap = grad_cam.generate(x_test)
    grad_cam.remove_hooks()
    print(f"[OK] GradCAM works: heatmap shape {heatmap.shape}")
    
    saliency = compute_saliency_map(model_mamba, x_test)
    print(f"[OK] Saliency works: shape {saliency.shape}")
    
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 70)
print("INTEGRATION TEST RESULTS")
print("=" * 70)

print("\n[IMPORTANT] Current Setup:")
print("  - CODE folder has NEW Mamba-based models.py")
print("  - Main directory has OLD Transformer-based models.py")
print("  - trainer.py imports from main directory (not CODE)")

print("\n[RECOMMENDATION] To use the new Mamba model:")
print("  Option 1: Replace main models.py with CODE/models.py")
print("  Option 2: Update trainer.py to import from CODE folder")

print("\n[STATUS] All Mamba components work correctly!")
print("  - Ready to integrate with training pipeline")
print("  - Just need to update import paths")

print("\n" + "=" * 70)
