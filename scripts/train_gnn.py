import torch
import torch.nn as nn
import os
import sys
import numpy as np

# Add directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.spatial_temporal_gnn import SpatialTemporalGNN
from scripts.respect_parser import REspectParser

def train_gnn():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load processed graph
    graph_path = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt"
    data = torch.load(graph_path, weights_only=False).to(device)
    
    model = SpatialTemporalGNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # We will train to predict density at step T+5 given step T
    # (Step 5 is the first snapshot after step 0 in this dataset)
    ammonia_dir = "/home/cse/Desktop/Electron./Electron/data/raw/ammonia_x/"
    parser = REspectParser(ammonia_dir)
    
    print("Loading density snapshots...")
    rho0 = torch.tensor(parser.parse_density(0), dtype=torch.float).to(device).view(-1, 1)
    rho5 = torch.tensor(parser.parse_density(5), dtype=torch.float).to(device).view(-1, 1)
    
    # Induced density is the target: delta_rho = rho_t - rho_0
    target = rho5 - rho0
    
    print("Starting GNN training on single snapshot (Initial -> Step 5)...")
    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        
        # Forward pass
        # data.x_dict contains initially 'grid' static features
        # we can replace it with current density
        x_dict = {
            'atom': data['atom'].x,
            'grid': rho0
        }
        
        pred_delta_rho = model(x_dict, data.edge_index_dict, 1)
        
        loss = criterion(pred_delta_rho, target)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1}/100, Loss: {loss.item():.8e}")

    # Save the model
    model_path = "/home/cse/Desktop/Electron./Electron/models/gnn_v1.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Saved GNN model to {model_path}")

if __name__ == "__main__":
    train_gnn()
