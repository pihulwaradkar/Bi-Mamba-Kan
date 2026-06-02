"""
Test script to verify all components work correctly
"""
import sys
import torch
import torch.nn as nn

print("=" * 60)
print("VERIFICATION TEST: Mamba Implementation")
print("=" * 60)

# Test 1: Import mamba_minimal
print("\n[Test 1] Importing mamba_minimal.py...")
try:
    sys.path.insert(0, 'CODE')
    from mamba_minimal import RMSNorm, MambaBlock
    print("✓ Successfully imported RMSNorm and MambaBlock")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 2: Test RMSNorm
print("\n[Test 2] Testing RMSNorm...")
try:
    norm = RMSNorm(d_model=64)
    x = torch.randn(2, 10, 64)  # (batch, seq_len, dim)
    output = norm(x)
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"✓ RMSNorm works correctly. Input: {x.shape}, Output: {output.shape}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 3: Test MambaBlock
print("\n[Test 3] Testing MambaBlock...")
try:
    mamba = MambaBlock(d_model=64, d_state=16, dropout=0.1)
    x = torch.randn(2, 10, 64)  # (batch, seq_len, dim)
    output = mamba(x)
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"✓ MambaBlock works correctly. Input: {x.shape}, Output: {output.shape}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 4: Import models.py
print("\n[Test 4] Importing models.py...")
try:
    from models import BiMambaBlock, ecgTransForm
    print("✓ Successfully imported BiMambaBlock and ecgTransForm")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 5: Test BiMambaBlock
print("\n[Test 5] Testing BiMambaBlock...")
try:
    bi_mamba = BiMambaBlock(d_model=64, d_state=16, dropout=0.1)
    x = torch.randn(2, 10, 64)  # (batch, seq_len, dim)
    output = bi_mamba(x)
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"✓ BiMambaBlock works correctly. Input: {x.shape}, Output: {output.shape}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 6: Test ecgTransForm model instantiation
print("\n[Test 6] Testing ecgTransForm model instantiation...")
try:
    # Create a simple config object
    class SimpleConfig:
        input_channels = 1
        mid_channels = 32
        final_out_channels = 64
        trans_dim = 64
        num_heads = 4
        num_classes = 5
        stride = 1
        dropout = 0.1
    
    configs = SimpleConfig()
    hparams = {"feature_dim": 64}
    
    model = ecgTransForm(configs, hparams)
    print(f"✓ ecgTransForm model created successfully")
    print(f"  - Model has {sum(p.numel() for p in model.parameters())} parameters")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Test forward pass
print("\n[Test 7] Testing ecgTransForm forward pass...")
try:
    x = torch.randn(2, 1, 187)  # (batch, channels, length) - typical ECG input
    output = model(x)
    assert output.shape == (2, 5), f"Output shape mismatch: {output.shape} vs (2, 5)"
    print(f"✓ Forward pass works correctly. Input: {x.shape}, Output: {output.shape}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 8: Test extract_features
print("\n[Test 8] Testing extract_features method...")
try:
    features = model.extract_features(x)
    assert features.shape == (2, 64), f"Features shape mismatch: {features.shape} vs (2, 64)"
    print(f"✓ extract_features works correctly. Features shape: {features.shape}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 9: Import explainability
print("\n[Test 9] Importing explainability.py...")
try:
    from explainability import GradCAM1D, compute_saliency_map, run_explanation
    print("✓ Successfully imported explainability tools")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 10: Test GradCAM1D
print("\n[Test 10] Testing GradCAM1D...")
try:
    model.eval()
    grad_cam = GradCAM1D(model, model.crm[-1])
    x_test = torch.randn(1, 1, 187)
    heatmap = grad_cam.generate(x_test)
    grad_cam.remove_hooks()
    assert heatmap.shape[0] > 0, "Heatmap is empty"
    print(f"✓ GradCAM1D works correctly. Heatmap shape: {heatmap.shape}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 11: Test Saliency Map
print("\n[Test 11] Testing Saliency Map...")
try:
    x_test = torch.randn(1, 1, 187)
    saliency = compute_saliency_map(model, x_test)
    assert saliency.shape[0] > 0, "Saliency map is empty"
    print(f"✓ Saliency Map works correctly. Saliency shape: {saliency.shape}")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("ALL TESTS PASSED! ✓")
print("=" * 60)
print("\nSummary:")
print("  ✓ mamba_minimal.py - RMSNorm and MambaBlock working")
print("  ✓ models.py - BiMambaBlock and ecgTransForm working")
print("  ✓ explainability.py - GradCAM and Saliency Map working")
print("\nThe implementation is ready to use!")
