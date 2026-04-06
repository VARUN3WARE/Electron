import torch
import torch.nn as nn
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.evolving_gnn import EvolvingAtomGNN

def train_evolving_gnn():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load processed 4-node graph (Ammonia)
    graph_path = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt"
    data = torch.load(graph_path, weights_only=False).to(device)
    y_full = data.y_dipole
    
    train_steps = 100
    y_train = y_full[:train_steps]
    
    model = EvolvingAtomGNN(in_channels=7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    criterion = nn.MSELoss()
    
    print(f"Training Refined GNN on first {train_steps} steps...")
    model.train()
    for epoch in range(500): # Increased epochs for better convergence
        optimizer.zero_grad()
        
        edge_dict = {('atom', 'interacts', 'atom'): data['atom', 'interacts', 'atom'].edge_index}
        x_dict = {'atom': data['atom'].x}
        
        pred_seq, _ = model(x_dict, edge_dict, train_steps)
        
        loss = criterion(pred_seq, y_train)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 100 == 0:
            print(f"Epoch {epoch+1}/500, Loss: {loss.item():.8e}")

    # Save v2 model
    model_path = "/home/cse/Desktop/Electron./Electron/models/gnn_v2_evolving.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Saved Refined GNN model to {model_path}")

if __name__ == "__main__":
    train_evolving_gnn()
