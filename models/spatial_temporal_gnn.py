import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, GATConv, SAGEConv, Linear
import torch.nn.functional as F

class SpatialTemporalGNN(nn.Module):
    def __init__(self, atom_in_channels=1, grid_in_channels=1, hidden_channels=64, num_layers=2):
        super(SpatialTemporalGNN, self).__init__()
        
        # 1. Encoders for different node types
        self.atom_encoder = nn.Linear(atom_in_channels, hidden_channels)
        self.grid_encoder = nn.Linear(grid_in_channels, hidden_channels)
        
        # 2. Heterogeneous Convolution (Spatial Layer)
        # We model 'atom influences grid'
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            conv = HeteroConv({
                ('atom', 'influences', 'grid'): SAGEConv((-1, -1), hidden_channels),
            }, aggr='mean')
            self.convs.append(conv)
            
        # 3. Temporal Propagator (RNN)
        self.temporal_layer = nn.GRU(hidden_channels, hidden_channels, batch_first=True)
        
        # 4. Decoder to Induced Density
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1)
        )

    def forward(self, x_dict, edge_index_dict, seq_len):
        # x_dict contains 'atom' and 'grid' features
        # 1. Encode
        h_dict = {
            'atom': self.atom_encoder(x_dict['atom']),
            'grid': self.grid_encoder(x_dict['grid'])
        }
        
        # 2. Spatial Passage
        for conv in self.convs:
            # Propagate info from atoms to grid points
            updates = conv(h_dict, edge_index_dict)
            h_dict['grid'] = updates['grid']
            h_dict['grid'] = F.relu(h_dict['grid'])
            
        # 3. Temporal step
        # For simplicity, we model the sequence propagation here
        # Actually, in a full simulation, we'd loop over time
        # Here we project the spatial embedding to time sequences if needed
        # Or take the embedding and run the GRU
        
        # Grid shape: (NumGridPoints, Hidden)
        # We need to add batch/sequence dimensions for GRU
        # (BatchSize=1, NumGridPoints, Hidden)
        grid_h = h_dict['grid'].unsqueeze(0)
        
        # We can repeat this for the sequence if we assume constant spatial features
        # or propagate hidden states. Let's assume we predict a sequence of updates.
        out, _ = self.temporal_layer(grid_h.repeat(1, seq_len, 1)) # (1, seq_len * num_grid, hidden)
        
        # This is a bit complex for a single message pass. 
        # Better: Predict next state from current state.
        
        return self.decoder(h_dict['grid'])

if __name__ == "__main__":
    # Test initialization
    model = SpatialTemporalGNN()
    print("SpatialTemporalGNN initialized successfully.")
    
    # Dummy data test
    x_dict = {
        'atom': torch.randn(4, 1),
        'grid': torch.randn(10540, 1)
    }
    edge_index_dict = {
        ('atom', 'influences', 'grid'): torch.randint(0, 4, (2, 20000)) # random connections
    }
    edge_index_dict[('atom', 'influences', 'grid')][1] = torch.randint(0, 10540, (20000,))
    
    out = model(x_dict, edge_index_dict, 1)
    print(f"Output shape: {out.shape}") # Should be (10540, 1)
