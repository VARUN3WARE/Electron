import torch
import torch.nn as nn
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.cluster_gnn_model import ClusterGNN

def train_cluster_gnn(train_steps=1000):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} for {train_steps} training steps...")
    
    # Load processed 32-node cluster graph
    graph_path = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_cluster_graph.pt"
    data = torch.load(graph_path, weights_only=False).to(device)
    y_full = data.y_dipole
    
    y_train = y_full[:train_steps]
    
    model = ClusterGNN(in_channels=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    criterion = nn.MSELoss()
    
    # If train_steps is large, we can afford fewer epochs for speed
    epochs = 400 if train_steps < 500 else 200
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        edge_dict = {('basin', 'interacts', 'basin'): data['basin', 'interacts', 'basin'].edge_index}
        x_dict = {'basin': data['basin'].x}
        pred_seq = model(x_dict, edge_dict, train_steps)
        loss = criterion(pred_seq, y_train)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.8e}")

    # Save model with distinctive name
    model_path = f"/home/cse/Desktop/Electron./Electron/models/gnn_cluster_{train_steps}.pt"
    torch.save(model.state_dict(), model_path)
    return model_path

if __name__ == "__main__":
    # Run the saturation study points
    for s in [500, 1000, 1400]:
        train_cluster_gnn(s)
