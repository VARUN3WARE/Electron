import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv
import torch.nn.functional as F

class ClusterGNN(nn.Module):
    def __init__(self, in_channels=4, hidden_channels=128, out_channels=3):
        super(ClusterGNN, self).__init__()
        
        # 1. Spatial Encoder
        self.encoder = nn.Linear(in_channels, hidden_channels)
        
        # 2. Dense Interaction
        self.conv = HeteroConv({
            ('basin', 'interacts', 'basin'): SAGEConv(hidden_channels, hidden_channels),
        }, aggr='mean')
        
        # 3. Autoregressive State Evolution
        self.gru_cell = nn.GRUCell(hidden_channels, hidden_channels)
        
        # 4. Global Dipole Readout
        self.readout = nn.Linear(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict, seq_len):
        h = F.relu(self.encoder(x_dict['basin'])) # (32, Hidden)
        
        all_global_mus = []
        for t in range(seq_len):
            # Spatial update
            h = self.conv({'basin': h}, edge_index_dict)['basin']
            h = F.relu(h)
            
            # Temporal update
            h = self.gru_cell(h, h)
            
            # Global dipole (Center of Charge)
            global_mu = self.readout(h.sum(dim=0))
            all_global_mus.append(global_mu)
            
        return torch.stack(all_global_mus)

if __name__ == "__main__":
    model = ClusterGNN()
    print("ClusterGNN (32-node) initialized.")
    x_dict = {'basin': torch.randn(32, 4)}
    edge_dict = {('basin', 'interacts', 'basin'): torch.tensor([[0,1], [1,0]])}
    pred = model(x_dict, edge_dict, 10)
    print(f"Sequence Prediction Shape: {pred.shape}") # (10, 3)
