import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv
import torch.nn.functional as F

class EvolvingAtomGNN(nn.Module):
    def __init__(self, in_channels=7, hidden_channels=128, out_channels=3):
        super(EvolvingAtomGNN, self).__init__()
        
        # 1. Physical Encoder
        self.encoder = nn.Linear(in_channels, hidden_channels)
        
        # 2. Spatial Interaction (Message Passing)
        self.conv = HeteroConv({
            ('atom', 'interacts', 'atom'): SAGEConv(hidden_channels, hidden_channels),
        }, aggr='mean')
        
        # 3. Autoregressive Recurrent Unit (State Evolution)
        self.gru_cell = nn.GRUCell(hidden_channels, hidden_channels)
        
        # 4. Readout Decoders
        self.global_readout = nn.Linear(hidden_channels, out_channels)
        self.node_readout = nn.Linear(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict, seq_len):
        h = F.relu(self.encoder(x_dict['atom'])) # (NumAtoms, Hidden)
        
        all_global_mus = []
        
        # Autoregressive Loop
        for t in range(seq_len):
            # Spatial update
            h_spatial = self.conv({'atom': h}, edge_index_dict)['atom']
            h = F.relu(h_spatial)
            
            # Temporal update
            # We treat the sequence as evolving the hidden state of each atom
            # (Simplified: aggregate and evolve or evolve each)
            h = self.gru_cell(h, h) # Self-correction over time
            
            # Readout global dipole at time t
            global_mu = self.global_readout(h.sum(dim=0))
            all_global_mus.append(global_mu)
            
        # Final per-node contribution for interpretability
        node_mus = self.node_readout(h)
        
        return torch.stack(all_global_mus), node_mus

if __name__ == "__main__":
    model = EvolvingAtomGNN()
    print("Refined EvolvingAtomGNN initialized.")
    x_dict = {'atom': torch.randn(4, 7)}
    edge_index_dict = {('atom', 'interacts', 'atom'): torch.tensor([[0,1,2,3,0,1],[1,2,3,0,2,3]])}
    global_mu, node_mus = model(x_dict, edge_index_dict, 10)
    print(f"Global Trajectory Shape: {global_mu.shape}") # (10, 3)
    print(f"Node Dipoles Shape: {node_mus.shape}") # (4, 3)
