import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, ConfusionMatrixDisplay
)
import json
import os
from model import LSTMAutoencoder

def main():
    save_dir = os.path.expanduser('~/uav_ids_ws/ml_ids')
    data_path = os.path.join(save_dir, 'processed_data.pt')
    model_path = os.path.join(save_dir, 'saved_models', 'lstm_ae_best.pth')
    thresh_path = os.path.join(save_dir, 'saved_models', 'threshold.json')
    results_dir = os.path.join(save_dir, 'results')
    
    print(">>> Loading preprocessed test tensors and trained model...")
    data = torch.load(data_path)
    X_test = data['X_test']
    y_test_multiclass = data['y_test'].numpy()
    
    with open(thresh_path, 'r') as f:
        threshold_info = json.load(f)
    threshold = threshold_info['recommended_threshold']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMAutoencoder(seq_len=30, num_features=13).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Run Inference across Test Dataset
    batch_size = 64
    test_loader = DataLoader(TensorDataset(X_test), batch_size=batch_size, shuffle=False)
    
    reconstruction_errors = []
    with torch.no_grad():
        for (batch_x,) in test_loader:
            batch_x = batch_x.to(device)
            rec = model(batch_x)
            # MSE per window across sequence length and features
            err = torch.mean((rec - batch_x) ** 2, dim=[1, 2]).cpu().numpy()
            reconstruction_errors.extend(err)
            
    errors = np.array(reconstruction_errors)
    
    # Binary Predictions based on Threshold
    preds_binary = (errors >= threshold).astype(int)
    y_test_binary = (y_test_multiclass > 0).astype(int)
    
    # 1. Overall Performance Metrics
    prec = precision_score(y_test_binary, preds_binary)
    rec = recall_score(y_test_binary, preds_binary)
    f1 = f1_score(y_test_binary, preds_binary)
    auc = roc_auc_score(y_test_binary, errors)
    tn, fp, fn, tp = confusion_matrix(y_test_binary, preds_binary).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    print("\n" + "="*55)
    print("        INTRUSION DETECTION SYSTEM BENCHMARK METRICS")
    print("="*55)
    print(f"  Anomaly Threshold (\u03c4):        {threshold:.4f}")
    print(f"  Precision:                    {prec*100:.2f}%")
    print(f"  Recall (Detection Rate):      {rec*100:.2f}%")
    print(f"  F1-Score:                     {f1*100:.2f}%")
    print(f"  ROC-AUC Score:                {auc:.4f}")
    print(f"  False Positive Rate (FPR):    {fpr*100:.2f}%")
    print("="*55)
    
    # 2. Per-Attack Vector Breakdown & Latency
    attack_names = {1: "Covert GPS Drift", 2: "Overt GPS Jump", 3: "MAVLink Velocity Hijack"}
    per_attack_metrics = {}
    
    print("\n>>> Per-Attack Vector Performance & Detection Latency:")
    for label_id, name in attack_names.items():
        mask = (y_test_multiclass == label_id)
        if np.any(mask):
            class_total = int(np.sum(mask))
            class_detected = int(np.sum(preds_binary[mask] == 1))
            class_recall = class_detected / class_total
            
            # Find detection latency (first trigger index)
            indices = np.where(mask)[0]
            detected_indices = np.where(mask & (preds_binary == 1))[0]
            if len(detected_indices) > 0:
                first_detect_idx = detected_indices[0]
                first_attack_idx = indices[0]
                # Each window stride is 0.05s (50 ms)
                latency_sec = max(0.0, (first_detect_idx - first_attack_idx) * 0.05)
            else:
                latency_sec = None
                
            latency_str = f"{latency_sec*1000:.1f} ms" if latency_sec is not None else "Not Detected"
            print(f"  [{name:23s}] Detection Rate: {class_recall*100:5.1f}% ({class_detected}/{class_total}) | Latency: {latency_str}")
            
            per_attack_metrics[name] = {
                'total_samples': class_total,
                'detected_samples': class_detected,
                'detection_rate': class_recall,
                'latency_seconds': latency_sec
            }

    # 3. Figure 1: Reconstruction Error Timeline vs Attacks
    # Time axis in seconds (0.05s per frame)
    time_axis = np.arange(len(errors)) * 0.05
    plt.figure(figsize=(12, 5))
    plt.plot(time_axis, errors, color='#1f77b4', lw=1.5, label='LSTM-AE Reconstruction Error')
    plt.axhline(y=threshold, color='#d62728', linestyle='--', lw=2, label=f'Threshold \u03c4 = {threshold:.2f}')
    
    # Highlight attack windows
    colors = {1: '#ffbb78', 2: '#98df8a', 3: '#c5b0d5'}
    for lbl, color in colors.items():
        mask = (y_test_multiclass == lbl)
        if np.any(mask):
            t_start = time_axis[np.where(mask)[0][0]]
            t_end = time_axis[np.where(mask)[0][-1]]
            plt.axvspan(t_start, t_end, color=color, alpha=0.35, label=f'{attack_names[lbl]} Window')
            
    plt.title('Real-Time Telemetry Anomaly Detection Timeline', fontsize=13, fontweight='bold')
    plt.xlabel('Mission Time (seconds)', fontsize=11)
    plt.ylabel('Reconstruction Error (MSE)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', fontsize=9)
    plt.tight_layout()
    timeline_path = os.path.join(results_dir, 'reconstruction_error_timeline.png')
    plt.savefig(timeline_path, dpi=300)
    plt.close()
    
    # 4. Figure 2: ROC Curve
    fpr_curve, tpr_curve, _ = roc_curve(y_test_binary, errors)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr_curve, tpr_curve, color='#2ca02c', lw=2.5, label=f'LSTM-AE (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=12, fontweight='bold')
    plt.xlabel('False Positive Rate (FPR)', fontsize=10)
    plt.ylabel('True Positive Rate (TPR)', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    roc_path = os.path.join(results_dir, 'roc_curve.png')
    plt.savefig(roc_path, dpi=300)
    plt.close()
    
    # 5. Figure 3: Confusion Matrix
    cm = confusion_matrix(y_test_binary, preds_binary)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Attack'])
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    plt.title('Confusion Matrix', fontsize=12, fontweight='bold')
    plt.tight_layout()
    cm_path = os.path.join(results_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    
    # Save Metrics JSON
    final_metrics = {
        'threshold': threshold,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'roc_auc': auc,
        'false_positive_rate': fpr,
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'per_attack': per_attack_metrics
    }
    metrics_file = os.path.join(results_dir, 'evaluation_metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(final_metrics, f, indent=4)
        
    print(f"\n>>> Figures saved to: {results_dir}")
    print(f">>> Full metrics JSON exported to: {metrics_file}")

if __name__ == '__main__':
    main()