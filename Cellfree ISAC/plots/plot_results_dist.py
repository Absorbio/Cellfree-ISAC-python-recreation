import numpy as np
import matplotlib.pyplot as plt
from results_loader import load_results  # Your translated load_results.py

def plot_results_dist(folder='output', selection_tag='dist'):
    """
    Plot simulation results for distance experiments (Fig. 4 equivalent).
    """
    # --- Load results ---
    res_table, legend_list = load_results(folder, selection_tag)
    res_table = np.array(res_table)  # ensure NumPy array

    # --- Prepare Legends ---
    new_legend_list = legend_list.copy()
    for i in range(2, len(legend_list)):
        txt = legend_list[i].split('-')
        tf = txt[0].split('+')
        if tf[0] == 'JSC':
            new_legend_list[i] = 'JSC Beam Optimization'
        else:
            new_legend_list[i] = f"{tf[0]} Sensing - {tf[1]} Comm"
    legend_list = new_legend_list

    # --- Group by distance ---
    distances = res_table[:, 0]  # Min UE-Target Distance
    dist_bins = np.arange(0, 55, 5)  # 0,5,10,...50
    dist_groups = np.digitize(distances, dist_bins)

    mean_dist = []
    for i in range(1, len(dist_bins)):
        bin_vals = distances[dist_groups == i]
        mean_dist.append(bin_vals.mean() if len(bin_vals) > 0 else np.nan)
    mean_dist = np.array(mean_dist)

    # --- Plotting ---
    line_styles = ["-", ":", "-.", "--", ":"]
    markers = ['x', 'o', 's', 'd', '|']
    style_counter = -1

    fig, axes = plt.subplots(2, 1, figsize=(8, 10))
    axes[0].set_title('Communication')
    axes[0].set_ylabel('Min Comm SINR')
    axes[1].set_title('Sensing')
    axes[1].set_ylabel('Target SNR')
    axes[1].set_xlabel('Target-Closest UE Distance (m)')

    num_cols = res_table.shape[1]

    for i in range(2, num_cols):
        ax = axes[0] if i % 2 == 1 else axes[1]
        if i % 2 == 1:
            style_counter = max(0, (style_counter + 1) % len(line_styles))

        data = res_table[:, i]
        mean_val = []
        for j in range(1, len(dist_bins)):
            bin_vals = data[dist_groups == j]
            mean_val.append(bin_vals.mean() if len(bin_vals) > 0 else np.nan)
        mean_val = np.array(mean_val)

        ax.plot(mean_dist, mean_val,
                linestyle=line_styles[style_counter],
                marker=markers[style_counter],
                label=legend_list[i])

        ax.grid(True)

    for ax in axes:
        ax.legend()

    plt.tight_layout()
    plt.show()
