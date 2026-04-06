import torch
import torch.nn as nn
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.cluster_gnn_model import ClusterGNN
from models.cluster_graph import ClusterGraphDataset

def transfer_cluster_water():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} for Cluster Water Transfer...")
    
    # 1. Prepare Water Cluster Graph (32ndndndnd nodes)
    water_dir = "/home/cse/Desktop/Electron./Electron/data/raw/water_x/"
    builder = ClusterGraphDataset(water_dir, 32)
    water_data = builder.construct_graph().to(device)
    y_full = water_data.y_dipole
    
    # 2. Load Ammonia-Trained Model (70% version)
    model = ClusterGNN(in_channels=4).to(device)
    ammonia_model_path = "/home/cse/Desktop/Electron./Electron/models/gnn_cluster_1400.pt"
    model.load_state_dict(torch.load(ammonia_model_path, map_location=device))
    
    # 3. Fine-tune on 100 steps of Water
    train_steps = 100
    y_train = y_full[:train_steps]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()
    
    print("Fine-tuning on 100 steps of Water...")
    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        edge_dict = {('basin', 'interacts', 'basin'): water_data['basin', 'interacts', 'basin'].edge_index}
        x_dict = {'basin': water_data['basin'].x}
        pred_seq = model(x_dict, edge_dict, train_steps)
        loss = criterion(pred_seq, y_train)
        loss.backward()
        optimizer.step()
    
    # 4. Predict full 2000 steps
    model.eval()
    with torch.no_grad():
        pred_full = model(x_dict, edge_dict, 2001).cpu().numpy()
        
    # 5. Plot Comparison
    plt.figure(figsize=(12, 6))
    plt.plot(y_full[:, 0].cpu().numpy(), 'k-', label='Exact Water TDDFT (X)', alpha=0.5)
    plt.plot(pred_full[:, 0], 'b--', label='32nd-node GNN Transfer (X)')
    plt.axvline(x=train_steps, color='r', linestyle='--', label='End of Fine-tuning')
    plt.title("High-Resolution Transfer Success: Ammonia -> Water (32ndnd-node)")
    plt.legend()
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/transfer_cluster_water.png")
    print("Saved high-res transfer result to data/transfer_cluster_water.png")

if __name__ == "__main__":
    transfer_cluster_water()
