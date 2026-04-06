import torch
import sys
import os
sys.path.append('/home/cse/Desktop/Electron./Electron/scripts')
from respect_parser import REspectParser

ammonia_dir = "/home/cse/Desktop/Electron./Electron/data/raw/ammonia_x/"
parser = REspectParser(ammonia_dir)
atoms, grid = parser.parse_xyz()

print("Testing integration for Step 0...")
basins = parser.integrate_to_basins(0, atoms, grid)
print(basins)

print("\nTesting integration for Step 5...")
basins5 = parser.integrate_to_basins(5, atoms, grid)
print(basins5)
