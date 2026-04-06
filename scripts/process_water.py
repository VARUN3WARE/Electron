import torch
import sys
import os
sys.path.append('/home/cse/Desktop/Electron./Electron/models')
from molecule_graph import MoleculeGraphDataset

water_dir = "/home/cse/Desktop/Electron./Electron/data/raw/water_x/"
builder = MoleculeGraphDataset(water_dir)
graph_data = builder.construct_graph()

print("\nWater Graph Construction Summary:")
print(f"Number of Atoms: {graph_data['atom'].num_nodes}")
print(f"Number of Edges: {graph_data['atom', 'interacts', 'atom'].edge_index.shape[1]}")
print(f"Target Dipole Shape: {graph_data.y_dipole.shape}")

processed_file = "/home/cse/Desktop/Electron./Electron/data/processed/water_graph.pt"
os.makedirs(os.path.dirname(processed_file), exist_ok=True)
torch.save(graph_data, processed_file)
print(f"Saved Water graph to {processed_file}")
