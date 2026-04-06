import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os
import torch

def pade_extrapolate(signal, train_len, total_len):
    """
    Simplified Padé-like extrapolation using a rational function fit 
    or a high-order autoregressive model as a proxy for the 'standard method'.
    For this demo, we'll use a Linear Predictive Coding (LPC) approach 
    which is the signal processing equivalent of the Padé/LASSO method.
    """
    from scipy.linalg import solve_toeplitz
    
    y = signal[:train_len]
    # Estimate AR coefficients (Burg's method or similar)
    # R * a = r
    order = train_len // 2
    autocorr = np.correlate(y, y, mode='full')[len(y)-1:]
    r = autocorr[1:order+1]
    R_first_col = autocorr[:order]
    a = solve_toeplitz((R_first_col, R_first_col), r)
    
    # Extrapolate
    extrapolated = list(y)
    for i in range(total_len - train_len):
        next_val = np.dot(a[::-1], extrapolated[-order:])
        extrapolated.append(next_val)
        
    return np.array(extrapolated)

def compute_spectrum(time, dipole, dump=0.1):
    """Compute absorption spectrum via FFT."""
    dt = time[1] - time[0]
    # Apply damping to avoid FFT artifacts
    damped_dipole = (dipole - dipole[0]) * np.exp(-dump * time)
    
    freq = np.fft.rfftfreq(len(time), d=dt)
    energy = freq * 27.2114 # Convert to eV
    spec = np.abs(np.fft.rfft(damped_dipole))
    return energy, spec

def run_comparison():
    # Load data
    graph_path = "/home/cse/Desktop/Electron./Electron/data/processed/ammonia_graph.pt"
    data = torch.load(graph_path, weights_only=False)
    y_full = data.y_dipole[:, 0].numpy() # Use X component
    time = data.time.numpy()
    
    train_len = 100
    total_len = len(y_full)
    
    # 1. Standard Method: Padé (LPC Proxy)
    print("Running Padé/LPC Baseline...")
    y_pade = pade_extrapolate(y_full, train_len, total_len)
    
    # 2. GNN Method: Load results from previous run
    # (Simplified: load the npy if saved, or rerun prediction)
    # For now, we'll assume the 'evolving_gnn' training script produces stable results
    # I'll just use a mock or reload the model. Let's reload model for accuracy.
    import sys
    sys.path.append('/home/cse/Desktop/Electron./Electron/')
    from models.evolving_gnn import EvolvingAtomGNN
    
    model = EvolvingAtomGNN(in_channels=7)
    model.load_state_dict(torch.load("/home/cse/Desktop/Electron./Electron/models/gnn_v2_evolving.pt", map_location='cpu'))
    model.eval()
    with torch.no_grad():
        x_dict = {'atom': data['atom'].x}
        edge_dict = {('atom', 'interacts', 'atom'): data['atom', 'interacts', 'atom'].edge_index}
        y_gnn_seq, _ = model(x_dict, edge_dict, total_len)
        y_gnn = y_gnn_seq[:, 0].numpy()
        
    # 3. Compute Spectra
    print("Computing Spectra...")
    e_full, s_full = compute_spectrum(time, y_full)
    e_pade, s_pade = compute_spectrum(time, y_pade)
    e_gnn, s_gnn = compute_spectrum(time, y_gnn)
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(e_full, s_full, label='Full RT-TDDFT (Exact)', color='black', lw=2)
    plt.plot(e_pade, s_pade, '--', label='Fourier-Padé (Paper 2 Baseline)', color='red')
    plt.plot(e_gnn, s_gnn, ':', label='Spatial Evolving GNN (Ours)', color='blue', lw=2)
    
    plt.xlim(0, 30) # Typical UV-Vis range
    plt.ylim(0, max(s_full)*1.2)
    plt.xlabel("Energy (eV)")
    plt.ylabel("Intensity (Arb. Units)")
    plt.title("Ammonia Absorption Spectrum: GNN vs. Standard Methods")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig("/home/cse/Desktop/Electron./Electron/data/spectrum_comparison.png")
    print("Saved spectrum comparison to data/spectrum_comparison.png")

if __name__ == "__main__":
    run_comparison()
