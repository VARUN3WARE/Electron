import torch
import torch.nn as nn
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.evolving_gnn import EvolvingAtomGNN

def transfer_to_water():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Water data
    water_path = "/home/cse/Desktop/Electron./Electron/data/processed/water_graph.pt"
    data = torch.load(water_path, weights_only=False).to(device)
    y_full = data.y_dipole
    
    # Load Ammonia-trained v2 model
    model = EvolvingAtomGNN(in_channels=7).to(device)
    model.load_state_dict(torch.load("/home/cse/Desktop/Electron./Electron/models/gnn_v2_evolving.pt", map_location=device))
    
    # FINETUNING: Train on only 50 steps of Water
    fine_steps = 50
    y_fine = y_full[:fine_steps]
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()
    
    print(f"Finetuning on first {fine_steps} steps of Water...")
    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        edge_dict = {('atom', 'interacts', 'atom'): data['atom', 'interacts', 'atom'].edge_index}
        x_dict = {'atom': data['atom'].x}
        pred_seq, _ = model(x_dict, edge_dict, fine_steps)
        loss = criterion(pred_seq, y_fine)
        loss.backward()
        optimizer.step()
    
    # Predict full trajectory
    model.eval()
    with torch.no_grad():
        pred_full, _ = model(x_dict, edge_dict, 2001)
        pred_full = pred_full.cpu().numpy()
    
    # Save comparison plot
    plt.figure(figsize=(12, 6))
    plt.plot(y_full[:, 0].cpu().numpy(), label='Water Exact (X)', color='black', alpha=0.5)
    plt.plot(pred_full[:, 0], '--', label='Finetuned GNN (X)', color='blue')
    plt.axvline(x=fine_steps, color='r', linestyle='--', label='End of Finetuning')
    plt.legend()
    plt.title("Transfer Learning: Ammonia -> Water (Finetuned on 50 steps)")
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/transfer_water_v2.png")
    print("Saved transfer result to data/transfer_water_v2.png")

if __name__ == "__main__":
    transfer_to_water()
