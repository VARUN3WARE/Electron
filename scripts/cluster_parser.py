import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import os
import torch
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from scripts.respect_parser import REspectParser

class ClusterBasinParser:
    def __init__(self, data_dir, n_clusters=32):
        self.parser = REspectParser(data_dir)
        self.n_clusters = n_clusters
        
    def cluster_density(self, time_step=0):
        """Cluster 10k grid points into N virtual basins."""
        # Load atoms and grid coordinates
        atoms_df, grid_pos = self.parser.parse_xyz()
        
        # Load density grid
        rho = self.parser.parse_density(time_step)
        if rho is None: return None
        
        # Perform K-Means on spatial coordinates (weighted by density)
        weights = np.abs(rho)
        coords = grid_pos
        
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=5, random_state=42)
        kmeans.fit(coords, sample_weight=weights)
        
        # Integrate basins
        # Create a temp dataframe for grouping
        temp_df = pd.DataFrame(coords, columns=['x', 'y', 'z'])
        temp_df['rho'] = rho
        temp_df['cluster'] = kmeans.labels_
        
        basins = temp_df.groupby('cluster').agg({
            'rho': 'sum',
            'x': 'mean',
            'y': 'mean',
            'z': 'mean'
        }).reset_index()
        
        # Add local dipole proxy (center of charge offset)
        # For simplicity in this PO-C, we'll use mean coords as centroids
        basins.columns = ['basin_id', 'integrated_charge', 'x', 'y', 'z']
        
        return basins, kmeans.cluster_centers_

if __name__ == "__main__":
    ammonia_dir = "/home/cse/Desktop/Electron./Electron/data/raw/ammonia_x/"
    c_parser = ClusterBasinParser(ammonia_dir, n_clusters=32)
    basins, centers = c_parser.cluster_density(0)
    
    print(f"Clustered 10,240 grid points into {len(basins)} Virtual Basins.")
    print(f"Basin 0 Integrated Charge: {basins.iloc[0]['integrated_charge']:.4f}")
    print(f"Sample Centroid: {centers[0]}")
