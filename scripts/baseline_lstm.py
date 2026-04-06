import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

class DipoleLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=64, num_layers=2):
        super(DipoleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, input_size)
    
    def forward(self, x):
        # x shape: (batch, seq_len, 3)
        out, _ = self.lstm(x)
        # return only the last sequence output if needed, or all for sequence prediction
        return self.linear(out)

def train_baseline():
    # Load processed dipole data
    graph_path = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt"
    if not os.path.exists(graph_path):
        print("Processed graph not found!")
        return
    
    data = torch.load(graph_path, weights_only=False)
    y = data.y_dipole # (2001, 3)
    
    # Normalize
    mean = y.mean(dim=0)
    std = y.std(dim=0)
    y_norm = (y - mean) / (std + 1e-8)
    
    # Create sequences: Input [0..t], Target [1..t+1]
    # Simple one-step ahead prediction for now
    seq_len = 100
    X_train = []
    Y_train = []
    
    for i in range(len(y_norm) - seq_len):
        X_train.append(y_norm[i:i+seq_len])
        Y_train.append(y_norm[i+1:i+seq_len+1])
        
    X_train = torch.stack(X_train)
    Y_train = torch.stack(Y_train)
    
    # Split train/test
    train_size = int(0.8 * len(X_train))
    X_tr, X_val = X_train[:train_size], X_train[train_size:]
    Y_tr, Y_val = Y_train[:train_size], Y_train[train_size:]
    
    model = DipoleLSTM()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 50
    print(f"Training Baseline LSTM on {train_size} sequences...")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(X_tr)
        loss = criterion(output, Y_tr)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_out = model(X_val)
                val_loss = criterion(val_out, Y_val)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}, Val Loss: {val_loss.item():.6f}")

    # Plot results
    model.eval()
    with torch.no_grad():
        test_pred = model(X_val[-1:]) # Predict last sequence
        plt.figure(figsize=(10, 5))
        plt.plot(Y_val[-1, :, 0].numpy(), label='True (X)')
        plt.plot(test_pred[0, :, 0].numpy(), '--', label='Pred (X)')
        plt.legend()
        plt.title("Baseline LSTM Dipole Prediction (Step-by-step)")
        plt.savefig("/home/cse/Desktop/Electron./Electron/data/baseline_result.png")
        print("Saved baseline plot to data/baseline_result.png")

if __name__ == "__main__":
    train_baseline()
