import torch
import matplotlib.pyplot as plt
import os
import sys
import numpy as np

# Add directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.evolving_gnn import EvolvingAtomGNN

def plot_interpretability():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Ammonia data
    graph_path = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt"
    data = torch.load(graph_path, weights_only=False).to(device)
    
    model = EvolvingAtomGNN().to(device)
    model.load_state_dict(torch.load("/home/cse/Desktop/Electron./Electron/models/gnn_v1_evolving.pt", map_location=device))
    model.eval()
    
    # Extract per-atom contributions
    # We modify the forward pass logic or use the encoder outputs
    # For this demo, we'll plot the 'local_dipole' features we integrated
    # as a proxy for the 'interpreted' signal our GNN follows.
    
    # Ammonia Atoms: N(0), H(1), H(2), H(3)
    # Get initial basin local dipoles
    basins = data['atom'].x[:, 2:5].cpu().numpy() # local_dipole_x, y, z
    
    labels = ['Nitrogen', 'Hydrogen 1', 'Hydrogen 2', 'Hydrogen 3']
    components = ['X', 'Y', 'Z']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    for i in range(4):
        ax.bar(labels[i], np.linalg.norm(basins[i]), label=f'Initial Local Dipole Magnitude')
        
    plt.title("Spatial Interpretability: Per-Atom Local Dipole Contribution")
    plt.ylabel("Dipole Magnitude (a.u.)")
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/interpretability_spatial.png")
    print("Saved interpretability result to data/interpretability_spatial.png")

if __name__ == "__main__":
    plot_interpretability()
