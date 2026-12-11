import torch
import numpy as np
import onnx
import onnxruntime as ort
import os
from model import LSTMAutoencoder

def main():
    save_dir = os.path.expanduser('~/uav_ids_ws/ml_ids')
    pytorch_model_path = os.path.join(save_dir, 'saved_models', 'lstm_ae_best.pth')
    onnx_model_path = os.path.join(save_dir, 'saved_models', 'ids_model.onnx')
    
    print(">>> Loading PyTorch trained weights...")
    model = LSTMAutoencoder(seq_len=30, num_features=10)
    model.load_state_dict(torch.load(pytorch_model_path, map_location='cpu'))
    model.eval()
    
    # Create dummy input matching our sliding window: (Batch=1, SeqLen=30, Features=13)
    dummy_input = torch.randn(1, 30, 10, dtype=torch.float32)
    
    # Export to ONNX
    print(f">>> Exporting model to ONNX graph: {onnx_model_path}")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_model_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input_telemetry_window'],
        output_names=['reconstructed_window'],
        dynamic_axes={
            'input_telemetry_window': {0: 'batch_size'},
            'reconstructed_window': {0: 'batch_size'}
        }
    )
    
    # 1. Verify ONNX model integrity
    onnx_model = onnx.load(onnx_model_path)
    onnx.checker.check_model(onnx_model)
    print(">>> ONNX model checker passed! Structural integrity confirmed.")
    
    # 2. Verify Output Parity between PyTorch and ONNX Runtime
    print(">>> Verifying numerical parity between PyTorch and ONNX Runtime...")
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()
        
    ort_session = ort.InferenceSession(onnx_model_path, providers=['CPUExecutionProvider'])
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_out = ort_session.run(None, ort_inputs)[0]
    
    max_diff = np.max(np.abs(torch_out - ort_out))
    print(f"Maximum absolute numerical difference: {max_diff:.8f}")
    assert max_diff < 1e-4, "Warning: Significant divergence between PyTorch and ONNX outputs!"
    print(">>> Numerical parity verified! Output discrepancy is negligible (< 1e-4).")
    
    # File size check
    file_size_kb = os.path.getsize(onnx_model_path) / 1024.0
    print(f">>> Compiled ONNX model size: {file_size_kb:.2f} KB (Extremely lightweight for edge compute).")

if __name__ == '__main__':
    main()