import torch
import matplotlib.pyplot as plt
import os
import sys
import numpy as np

# Add directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.evolving_gnn import EvolvingAtomGNN

def test_generalization():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Water data
    water_path = "/home/cse/Desktop/Electron./Electron/data/processed/water_graph.pt"
    data = torch.load(water_path, weights_only=False).to(device)
    y_full = data.y_dipole.cpu().numpy()
    
    # Load Ammonia-trained model
    model = EvolvingAtomGNN().to(device)
    model.load_state_dict(torch.load("/home/cse/Desktop/Electron./Electron/models/gnn_v1_evolving.pt", map_location=device))
    model.eval()
    
    # Zero-shot prediction (extrapolate 2001 steps)
    with torch.no_grad():
        edge_dict = {('atom', 'interacts', 'atom'): data['atom', 'interacts', 'atom'].edge_index}
        x_dict = {'atom': data['atom'].x}
        pred_full = model(x_dict, edge_dict, 2001).cpu().numpy()
    
    # Visualization: Compare Water Ground Truth vs Ammonia-trained GNN
    plt.figure(figsize=(12, 6))
    plt.plot(y_full[:, 0], label='Water Exact (X)', color='black', alpha=0.5)
    plt.plot(pred_full[:, 0], '--', label='GNN Zero-Shot Prediction (X)', color='blue')
    
    plt.legend()
    plt.title("Cross-Molecule Generalization: Trained on NH3, Tested on H2O")
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/generalization_h2o.png")
    print("Saved generalization result to data/generalization_h2o.png")

if __name__ == "__main__":
    test_generalization()
