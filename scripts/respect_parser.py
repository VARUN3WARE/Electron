import os
import re
import numpy as np
import pandas as pd
import torch

class REspectParser:
    def __init__(self, directory):
        self.directory = directory
        self.out_file = os.path.join(directory, "rvlab.tdscf.out")
        self.xyz_file = os.path.join(directory, "rvlab.tdscf.xyz")
        
    def parse_xyz(self):
        """Extract atoms and grid coordinates from .xyz file."""
        atoms = []
        grid = []
        mode = None
        
        with open(self.xyz_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                
                if "[Atoms]" in line:
                    mode = "atoms"
                    continue
                elif "[Grid]" in line:
                    mode = "grid"
                    continue
                
                parts = line.split()
                if mode == "atoms":
                    # Atom label, index, Z, X, Y, Z
                    atoms.append({
                        "label": parts[0],
                        "index": int(parts[1]),
                        "Z": int(parts[2]),
                        "x": float(parts[3]),
                        "y": float(parts[4]),
                        "z": float(parts[5])
                    })
                elif mode == "grid":
                    # Index, X, Y, Z
                    grid.append([float(parts[1]), float(parts[2]), float(parts[3])])
        
        return pd.DataFrame(atoms), np.array(grid)

    def parse_dipole(self):
        """Extract induced dipole moments and GS population from .out file."""
        dipole_data = []
        # Regex to match: Step EAS:   1999    399.8000      -56.488073607784    -0.001698803294    -0.000000550288     0.000001616447     0.999999586540
        pattern = re.compile(r"Step EAS:\s+(\d+)\s+([\d\.]+)\s+([\-\d\.]+)\s+([\-\d\.]+)\s+([\-\d\.]+)\s+([\-\d\.]+)\s+([\d\.]+)")
        
        with open(self.out_file, 'r') as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    dipole_data.append({
                        "step": int(match.group(1)),
                        "time": float(match.group(2)),
                        "energy": float(match.group(3)),
                        "mux": float(match.group(4)),
                        "muy": float(match.group(5)),
                        "muz": float(match.group(6)),
                        "gs_pop": float(match.group(7))
                    })
        
        return pd.DataFrame(dipole_data)

    def parse_density(self, step):
        """Parse a single .rho file for a given step. Indices are 1-based."""
        filename = os.path.join(self.directory, f"rvlab.tdscf.rho.{step:05d}")
        if not os.path.exists(filename):
            print(f"Warning: {filename} not found.")
            return None
        
        density = []
        with open(filename, 'r') as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    # Index, Value
                    density.append(float(parts[1]))
        return np.array(density)

    def integrate_to_basins(self, step, atoms_df, grid_pos):
        """Integrate density across grid points assigned to each atom's proximity basin."""
        rho = self.parse_density(step)
        if rho is None: return None
        
        # Convert to torch for fast distance calculation
        grid_pos_t = torch.tensor(grid_pos, dtype=torch.float)
        atom_pos_t = torch.tensor(atoms_df[['x', 'y', 'z']].values, dtype=torch.float)
        
        # Compute distances and assign each grid point to nearest atom
        dists = torch.cdist(grid_pos_t, atom_pos_t)
        basin_labels = torch.argmin(dists, dim=1)
        
        rho_t = torch.tensor(rho, dtype=torch.float)
        basin_data = []
        for i in range(len(atom_pos_t)):
            mask = (basin_labels == i)
            # Integrated Charge (Scalar)
            charge = rho_t[mask].sum().item()
            
            # Local Dipole (Vector relative to atom center): sum(rho * (r - R_atom))
            relative_pos = grid_pos_t[mask] - atom_pos_t[i]
            local_dipole = (rho_t[mask].view(-1, 1) * relative_pos).sum(dim=0).tolist()
            
            basin_data.append({
                "atom_index": i,
                "integrated_charge": charge,
                "local_dipole_x": local_dipole[0],
                "local_dipole_y": local_dipole[1],
                "local_dipole_z": local_dipole[2]
            })
            
        return pd.DataFrame(basin_data)

if __name__ == "__main__":
    # Test for Ammonia
    ammonia_dir = "/home/cse/Desktop/Electron./Electron/data/raw/ammonia_x/"
    parser = REspectParser(ammonia_dir)
    
    print("Parsing XYZ...")
    atoms, grid = parser.parse_xyz()
    print(f"Found {len(atoms)} atoms and {len(grid)} grid points.")
    
    print("Parsing Dipole moments...")
    dipole_df = parser.parse_dipole()
    print(f"Extracted {len(dipole_df)} time steps.")
    
    # Test density parsing for step 0 and 5
    print("Testing density parsing...")
    rho0 = parser.parse_density(0)
    rho5 = parser.parse_density(5)
    if rho0 is not None and rho5 is not None:
        print(f"Density shapes: {rho0.shape}, {rho5.shape}")
        print(f"Initial density sum: {rho0.sum():.4f}")
    
    # Save processed data (example)
    # processed_dir = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_x/"
    # os.makedirs(processed_dir, exist_ok=True)
    # dipole_df.to_csv(os.path.join(processed_dir, "dipole.csv"), index=False)
    # np.save(os.path.join(processed_dir, "grid.npy"), grid)
    # atoms.to_csv(os.path.join(processed_dir, "atoms.csv"), index=False)
