import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from model import LSTMAutoencoder

def main():
    save_dir = os.path.expanduser('~/uav_ids_ws/ml_ids')
    data_path = os.path.join(save_dir, 'processed_data.pt')
    
    print(">>> Loading preprocessed tensors...")
    data = torch.load(data_path)
    X_train = data['X_train']
    X_val = data['X_val']
    
    print(f"Train windows: {X_train.shape} | Val windows: {X_val.shape}")
    
    # Create PyTorch DataLoaders
    batch_size = 64
    train_loader = DataLoader(TensorDataset(X_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val), batch_size=batch_size, shuffle=False)
    
    # Initialize Model, Criterion, Optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">>> Training on device: {device}")
    
    model = LSTMAutoencoder(seq_len=30, num_features=10).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    epochs = 20
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    best_model_path = os.path.join(save_dir, 'saved_models', 'lstm_ae_best.pth')
    
    print("\n>>> Starting Model Training (Physics Manifold Learning)...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_train_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * batch_x.size(0)
            
        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        
        # Validation
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device)
                reconstructed = model(batch_x)
                loss = criterion(reconstructed, batch_x)
                running_val_loss += loss.item() * batch_x.size(0)
                
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        scheduler.step(epoch_val_loss)
        
        # Checkpoint best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), best_model_path)
            saved_indicator = " [*Best Model Saved*]"
        else:
            saved_indicator = ""
            
        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train MSE: {epoch_train_loss:.6f} | Val MSE: {epoch_val_loss:.6f}{saved_indicator}")

    # Plot Training Loss Curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, epochs + 1), train_losses, label='Train MSE Loss', color='#1f77b4', lw=2)
    plt.plot(range(1, epochs + 1), val_losses, label='Validation MSE Loss', color='#ff7f0e', lw=2)
    plt.title('Physics-Consistent LSTM-Autoencoder Loss Curve', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('Reconstruction Loss (MSE)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    loss_plot_path = os.path.join(save_dir, 'results', 'training_loss.png')
    plt.savefig(loss_plot_path, dpi=300)
    plt.close()
    print(f"\n>>> Loss plot saved to: {loss_plot_path}")
    
    # Calculate Statistical Anomaly Threshold on Unseen Validation Data
    print(">>> Calculating dynamic anomaly detection threshold...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    val_errors = []
    with torch.no_grad():
        for (batch_x,) in val_loader:
            batch_x = batch_x.to(device)
            rec = model(batch_x)
            # Per-window MSE
            err = torch.mean((rec - batch_x) ** 2, dim=[1, 2]).cpu().numpy()
            val_errors.extend(err)
            
    val_errors = np.array(val_errors)
    mu_val = float(np.mean(val_errors))
    std_val = float(np.std(val_errors))
    threshold_3sigma = mu_val + 3.0 * std_val
    threshold_percentile = float(np.percentile(val_errors, 99.5))
    
    threshold_info = {
        'mean_val_error': mu_val,
        'std_val_error': std_val,
        'threshold_3sigma': threshold_3sigma,
        'threshold_percentile_99_5': threshold_percentile,
        'recommended_threshold': threshold_3sigma
    }
    
    threshold_file = os.path.join(save_dir, 'saved_models', 'threshold.json')
    with open(threshold_file, 'w') as f:
        json.dump(threshold_info, f, indent=4)
        
    print(f"Validation Error Mean: {mu_val:.6f} | Std: {std_val:.6f}")
    print(f"Computed Detection Threshold (3-Sigma): {threshold_3sigma:.6f}")
    print(f"Threshold metadata saved to: {threshold_file}")

if __name__ == '__main__':
    main()
