import torch
import matplotlib.pyplot as plt
import os
import sys
import numpy as np

# Add directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.spatial_temporal_gnn import SpatialTemporalGNN
from scripts.respect_parser import REspectParser

def verify_results():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    graph_path = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt"
    data = torch.load(graph_path, weights_only=False).to(device)
    
    ammonia_dir = "/home/cse/Desktop/Electron./Electron/data/raw/ammonia_x/"
    parser = REspectParser(ammonia_dir)
    rho0 = torch.tensor(parser.parse_density(0), dtype=torch.float).to(device).view(-1, 1)
    rho5 = torch.tensor(parser.parse_density(5), dtype=torch.float).to(device).view(-1, 1)
    target_delta = (rho5 - rho0).cpu().numpy()
    
    # Load model
    model = SpatialTemporalGNN().to(device)
    model.load_state_dict(torch.load("/home/cse/Desktop/Electron./Electron/models/gnn_v1.pt", weights_only=True))
    model.eval()
    
    # Predict
    with torch.no_grad():
        x_dict = {'atom': data['atom'].x, 'grid': rho0}
        pred_delta = model(x_dict, data.edge_index_dict, 1).cpu().numpy()
    
    # Visualization: Plot density change along the grid index (1D projection)
    plt.figure(figsize=(12, 6))
    plt.plot(target_delta[:1000], label='Ground Truth (Step 5 - 0)', alpha=0.7)
    plt.plot(pred_delta[:1000], '--', label='GNN Prediction', alpha=0.7)
    plt.legend()
    plt.title("Spatial Density Interaction: GNN vs. RT-TDDFT (First 1000 Grid Points)")
    plt.xlabel("Grid Point Index")
    plt.ylabel("Induced Charge Density")
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/gnn_verification.png")
    print("Saved verification result to data/gnn_verification.png")

if __name__ == "__main__":
    verify_results()
