import numpy as np
import matplotlib.pyplot as plt
from set_default_plot import set_default_plot

# Load results
results = np.load('results_20-Nov-2022_20-37-56.npy', allow_pickle=True)
sample = 2  # Python uses 0-based indexing
s = results[sample]

# Set default plot style
set_default_plot()

plt.figure()
# Plot APs
plt.plot(s['AP'][:, 0], s['AP'][:, 1], 'bs', label='AP')
# Plot UEs
plt.plot(s['UE'][:, 0], s['UE'][:, 1], 'rx', label='UE')
# Plot Targets
plt.plot(s['Target'][:, 0], s['Target'][:, 1], 'ko', label='Target')

plt.grid(True)
plt.xlim([-10, 110])
plt.ylim([-10, 60])
plt.legend()
plt.xlabel('X position (m)')
plt.ylabel('Y position (m)')
plt.title(f'Sample {sample + 1} positions')
plt.show()
