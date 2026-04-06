import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.cluster_gnn_model import ClusterGNN
from scripts.compare_methods import compute_spectrum

def plot_convergence():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Data
    data = torch.load("/home/cse/Desktop/Electron./Electron/data/processed/ammonia_cluster_graph.pt", weights_only=False)
    time = data.time.numpy()
    y_full = data.y_dipole[:, 0].numpy()
    
    # Compute Exact Spectrum
    e, s_full = compute_spectrum(time, y_full)
    
    plt.figure(figsize=(12, 6))
    plt.plot(e, s_full, label='Exact TDDFT', color='black', alpha=0.5, lw=2)
    
    # Test different models
    labels = {100: '5% (100ndnd steps)', 500: '25% (500ndnd steps)', 1000: '50% (1000ndnd steps)', 1400: '70% (1400ndnd steps)'}
    colors = ['red', 'green', 'blue', 'orange']
    
    for i, (steps, label) in enumerate(labels.items()):
        # Handle the v3_cluster name for the 100-step one if it exists, or just use the pattern
        path = f"/home/cse/Desktop/Electron./Electron/models/gnn_cluster_{steps}.pt"
        if steps == 100 and not os.path.exists(path):
            path = "/home/cse/Desktop/Electron./Electron/models/gnn_v3_cluster.pt"
            
        if not os.path.exists(path):
            print(f"Warning: {path} not found.")
            continue
            
        model = ClusterGNN(in_channels=4)
        model.load_state_dict(torch.load(path, map_location='cpu'))
        model.eval()
        
        with torch.no_grad():
            y_pred = model({'basin': data['basin'].x}, {('basin', 'interacts', 'basin'): data['basin', 'interacts', 'basin'].edge_index}, 2001)[:, 0].numpy()
            
        _, s_pred = compute_spectrum(time, y_pred)
        plt.plot(e, s_pred, label=f'GNN Train: {label}', color=colors[i], alpha=0.8)

    plt.xlim(5, 25)
    plt.title("Spectral Convergence Study: Impact of Training Window Size")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/spectral_convergence.png")
    print("Saved convergence plot to data/spectral_convergence.png")

if __name__ == "__main__":
    plot_convergence()
