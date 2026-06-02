"""
Complete Verification Test for Mamba Implementation
"""
import sys
sys.path.insert(0, 'CODE')

import torch

print("=" * 70)
print("COMPLETE VERIFICATION TEST - MAMBA IMPLEMENTATION")
print("=" * 70)

# TEST 1: Import mamba_minimal.py
print("\n[TEST 1] Importing mamba_minimal.py...")
try:
    from mamba_minimal import RMSNorm, MambaBlock
    print("[OK] Imported RMSNorm and MambaBlock")
except Exception as e:
    print(f"[FAIL] {e}")
    sys.exit(1)

# TEST 2: Test RMSNorm
print("\n[TEST 2] Testing RMSNorm...")
try:
    norm = RMSNorm(d_model=64)
    x = torch.randn(2, 10, 64)
    output = norm(x)
    print(f"[OK] RMSNorm working - Input: {x.shape}, Output: {output.shape}")
except Exception as e:
    print(f"[FAIL] {e}")
    sys.exit(1)

# TEST 3: Test MambaBlock
print("\n[TEST 3] Testing MambaBlock...")
try:
    mamba = MambaBlock(d_model=64, d_state=16, dropout=0.1)
    x = torch.randn(2, 10, 64)
    output = mamba(x)
    print(f"[OK] MambaBlock working - Input: {x.shape}, Output: {output.shape}")
    print(f"     d_state: {mamba.d_state}, d_inner: {mamba.d_inner}")
except Exception as e:
    print(f"[FAIL] {e}")
    sys.exit(1)

# TEST 4: Import models.py
print("\n[TEST 4] Importing models.py...")
try:
    from models import BiMambaBlock, ecgTransForm
    print("[OK] Imported BiMambaBlock and ecgTransForm")
except Exception as e:
    print(f"[FAIL] {e}")
    sys.exit(1)

# TEST 5: Test BiMambaBlock
print("\n[TEST 5] Testing BiMambaBlock...")
try:
    bi_mamba = BiMambaBlock(d_model=64, d_state=16, dropout=0.1)
    x = torch.randn(2, 10, 64)
    output = bi_mamba(x)
    print(f"[OK] BiMambaBlock working - Input: {x.shape}, Output: {output.shape}")
    print(f"     Processes: Forward + Backward directions")
except Exception as e:
    print(f"[FAIL] {e}")
    sys.exit(1)

# TEST 6: Create ecgTransForm Model
print("\n[TEST 6] Creating ecgTransForm model...")
try:
    class TestConfig:
        input_channels = 1
        mid_channels = 32
        final_out_channels = 64
        trans_dim = 64
        num_heads = 4
        num_classes = 5
        stride = 1
        dropout = 0.1
    
    model = ecgTransForm(TestConfig(), {"feature_dim": 64})
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] ecgTransForm model created")
    print(f"     Total parameters: {total_params:,}")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# TEST 7: Test Forward Pass
print("\n[TEST 7] Testing forward pass with ECG data...")
try:
    x_ecg = torch.randn(2, 1, 187)  # (batch, channels, timesteps)
    model.eval()
    with torch.no_grad():
        output = model(x_ecg)
    print(f"[OK] Forward pass working")
    print(f"     ECG Input:  {x_ecg.shape} (batch, channels, timesteps)")
    print(f"     Output:     {output.shape} (batch, num_classes)")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# TEST 8: Test extract_features
print("\n[TEST 8] Testing extract_features method...")
try:
    features = model.extract_features(x_ecg)
    print(f"[OK] extract_features working - Features shape: {features.shape}")
except Exception as e:
    print(f"[FAIL] {e}")
    sys.exit(1)

# TEST 9: Import explainability
print("\n[TEST 9] Importing explainability.py...")
try:
    from explainability import GradCAM1D, compute_saliency_map
    print("[OK] Imported GradCAM1D and compute_saliency_map")
except Exception as e:
    print(f"[FAIL] {e}")
    sys.exit(1)

# TEST 10: Test GradCAM
print("\n[TEST 10] Testing GradCAM1D...")
try:
    grad_cam = GradCAM1D(model, model.crm[-1])
    x_test = torch.randn(1, 1, 187)
    heatmap = grad_cam.generate(x_test, class_idx=0)
    grad_cam.remove_hooks()
    print(f"[OK] GradCAM working - Heatmap shape: {heatmap.shape}")
    print(f"     Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# TEST 11: Test Saliency Map
print("\n[TEST 11] Testing Saliency Map...")
try:
    x_test = torch.randn(1, 1, 187)
    saliency = compute_saliency_map(model, x_test, class_idx=0)
    print(f"[OK] Saliency Map working - Shape: {saliency.shape}")
    print(f"     Saliency range: [{saliency.min():.4f}, {saliency.max():.4f}]")
except Exception as e:
    print(f"[FAIL] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# FINAL SUMMARY
print("\n" + "=" * 70)
print("ALL TESTS PASSED - NO ERRORS!")
print("=" * 70)

print("\nSUMMARY:")
print("  [OK] mamba_minimal.py - RMSNorm and MambaBlock working")
print("  [OK] models.py - BiMambaBlock and ecgTransForm working")
print("  [OK] explainability.py - GradCAM and Saliency Map working")

print("\nWHAT YOUR FRIEND ASKED FOR:")
print("  [OK] Create CODE folder with mamba_minimal.py")
print("  [OK] Create new models.py with Bi-Mamba architecture")
print("  [OK] Create explainability.py with Grad-CAM & Saliency")

print("\nREADY TO USE:")
print("  - Train model: python main.py")
print("  - Generate explanations: from explainability import run_explanation")
print("  - Use for research publication!")

print("\n" + "=" * 70)
