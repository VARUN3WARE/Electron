import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.evolving_gnn import EvolvingAtomGNN
from models.cluster_gnn_model import ClusterGNN
from scripts.compare_methods import compute_spectrum

def compare_resolutions():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Data
    data_4 = torch.load("/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt", weights_only=False)
    data_32 = torch.load("/home/cse/Desktop/Electron./Electron/data/processed/ammonia_cluster_graph.pt", weights_only=False)
    time = data_4.time.numpy()
    y_full = data_4.y_dipole[:, 0].numpy()
    
    # 2. Predicted 4-node Dipole
    model_4 = EvolvingAtomGNN(in_channels=7)
    model_4.load_state_dict(torch.load("/home/cse/Desktop/Electron./Electron/models/gnn_v2_evolving.pt", map_location='cpu'))
    model_4.eval()
    with torch.no_grad():
        y_4_seq, _ = model_4({'atom': data_4['atom'].x}, {('atom', 'interacts', 'atom'): data_4['atom', 'interacts', 'atom'].edge_index}, 2001)
        y_4 = y_4_seq[:, 0].numpy()

    # 3. Predicted 32-node Dipole
    model_32 = ClusterGNN(in_channels=4)
    model_32.load_state_dict(torch.load("/home/cse/Desktop/Electron./Electron/models/gnn_v3_cluster.pt", map_location='cpu'))
    model_32.eval()
    with torch.no_grad():
        y_32_seq = model_32({'basin': data_32['basin'].x}, {('basin', 'interacts', 'basin'): data_32['basin', 'interacts', 'basin'].edge_index}, 2001)
        y_32 = y_32_seq[:, 0].numpy()

    # 4. Compute Spectra
    e, s_full = compute_spectrum(time, y_full)
    _, s_4 = compute_spectrum(time, y_4)
    _, s_32 = compute_spectrum(time, y_32)
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(e, s_full, label='Exact TDDFT', color='black', alpha=0.5)
    plt.plot(e, s_4, '--', label='4nd-node Basin GNN', color='red')
    plt.plot(e, s_32, label='32nd-node Cluster GNN (High-Res)', color='blue', lw=2)
    
    plt.xlim(5, 25)
    plt.title("Resolution Debate: 4nd-node vs 32nd-node GNN Spectral Fidelity")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/resolution_comparison.png")
    print("Saved resolution comparison to data/resolution_comparison.png")

if __name__ == "__main__":
    compare_resolutions()
