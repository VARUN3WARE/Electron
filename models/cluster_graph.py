import torch
from torch_geometric.data import HeteroData
import numpy as np
import pandas as pd
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from scripts.cluster_parser import ClusterBasinParser

class ClusterGraphDataset:
    def __init__(self, data_dir, n_clusters=32):
        self.parser = ClusterBasinParser(data_dir, n_clusters)
        self.n_clusters = n_clusters
        
    def construct_graph(self):
        print(f"Loading and clustering data from {self.parser.parser.directory}...")
        
        # 1. Cluster initial state for centers
        basins_t0, centers = self.parser.cluster_density(0)
        
        data = HeteroData()
        
        # 2. Node Features for the 32 Virtual Basins
        # Features: [Charge, X, Y, Z]
        node_features = torch.tensor(basins_t0[['integrated_charge', 'x', 'y', 'z']].values, dtype=torch.float)
        data['basin'].x = node_features
        data['basin'].pos = torch.tensor(centers, dtype=torch.float)
        
        # 3. Edges (Fully connected between centroids)
        num_basins = len(basins_t0)
        edge_index = []
        for i in range(num_basins):
            for j in range(num_basins):
                if i != j:
                    edge_index.append([i, j])
        data['basin', 'interacts', 'basin'].edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        
        # 4. Target Dipole
        dipole_df = self.parser.parser.parse_dipole()
        data.y_dipole = torch.tensor(dipole_df[['mux', 'muy', 'muz']].values, dtype=torch.float)
        data.time = torch.tensor(dipole_df['time'].values, dtype=torch.float)
        
        return data

if __name__ == "__main__":
    ammonia_dir = "/home/cse/Desktop/Electron./Electron/data/raw/ammonia_x/"
    builder = ClusterGraphDataset(ammonia_dir, 32)
    graph_data = builder.construct_graph()
    
    print("\nCluster Graph Summary:")
    print(f"Number of Basins: {graph_data['basin'].num_nodes}")
    print(f"Number of Edges: {graph_data['basin', 'interacts', 'basin'].edge_index.shape[1]}")
    
    # Save the graph
    torch.save(graph_data, "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_cluster_graph.pt")
    print("Saved cluster graph to data/processed/ammonia_cluster_graph.pt")
