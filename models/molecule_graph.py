import torch
from torch_geometric.data import HeteroData
import numpy as np
import os
import sys

# Add scripts directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from respect_parser import REspectParser

class MoleculeGraphDataset:
    def __init__(self, raw_dir, cutoff=3.0):
        self.raw_dir = raw_dir
        self.cutoff = cutoff
        self.parser = REspectParser(raw_dir)
        
    def construct_graph(self):
        """Construct a 4-node graph using basin-integrated features."""
        print(f"Loading data from {self.raw_dir}...")
        atoms_df, grid_pos = self.parser.parse_xyz()
        dipole_df = self.parser.parse_dipole()
        
        # We model the system as a simple 4-node graph at each timestep
        # Here we construct the INITIAL graph (t=0)
        basins = self.parser.integrate_to_basins(0, atoms_df, grid_pos)
        
        data = HeteroData()
        
        # 1. Node Features (4 Atoms)
        # Features: [Z, Charge, Dipole_X, Y, Z, Electronegativity, Radius]
        # Adding constants for N (7, 3.04, 0.75) and O (8, 3.44, 0.73)
        # And H (1, 2.20, 0.31)
        z_map = {7: [3.04, 0.75], 8: [3.44, 0.73], 1: [2.20, 0.31]}
        
        z_val = atoms_df['Z'].values
        extra_feats = torch.tensor([z_map[z] for z in z_val], dtype=torch.float)
        
        z_feat = torch.tensor(z_val, dtype=torch.float).view(-1, 1)
        charge_feat = torch.tensor(basins['integrated_charge'].values, dtype=torch.float).view(-1, 1)
        local_mu_feat = torch.tensor(basins[['local_dipole_x', 'local_dipole_y', 'local_dipole_z']].values, dtype=torch.float)
        
        node_features = torch.cat([z_feat, charge_feat, local_mu_feat, extra_feats], dim=1)
        data['atom'].x = node_features
        data['atom'].pos = torch.tensor(atoms_df[['x', 'y', 'z']].values, dtype=torch.float)
        
        # 2. Edges: Fully Connected Atoms (6 edges for Ammonia)
        num_atoms = len(atoms_df)
        edge_index = []
        edge_attr = []
        for i in range(num_atoms):
            for j in range(num_atoms):
                if i != j:
                    edge_index.append([i, j])
                    # Feature: 1/dist
                    dist = torch.norm(data['atom'].pos[i] - data['atom'].pos[j])
                    edge_attr.append([1.0 / (dist + 1e-6)])
        
        data['atom', 'interacts', 'atom'].edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        data['atom', 'interacts', 'atom'].edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        
        # 3. Targets: Global Dipole Time Series
        data.y_dipole = torch.tensor(dipole_df[['mux', 'muy', 'muz']].values, dtype=torch.float)
        data.time = torch.tensor(dipole_df['time'].values, dtype=torch.float)
        
        return data

if __name__ == "__main__":
    ammonia_dir = "/home/cse/Desktop/Electron./Electron/data/raw/ammonia_x/"
    builder = MoleculeGraphDataset(ammonia_dir)
    
    graph_data = builder.construct_graph()
    
    print("\nGraph Construction Summary:")
    print(f"Number of Atoms: {graph_data['atom'].num_nodes}")
    print(f"Number of Edges (Atom-Atom): {graph_data['atom', 'interacts', 'atom'].edge_index.shape[1]}")
    print(f"Target Dipole Shape: {graph_data.y_dipole.shape}")
    
    # Save the graph
    processed_file = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt"
    os.makedirs(os.path.dirname(processed_file), exist_ok=True)
    torch.save(graph_data, processed_file)
    print(f"Saved graph to {processed_file}")
