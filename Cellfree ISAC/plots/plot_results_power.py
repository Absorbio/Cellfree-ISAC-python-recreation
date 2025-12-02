import numpy as np
import matplotlib.pyplot as plt
from results_loader import load_results  # Your translated load_results.py

def plot_results_power(folder='output', selection_tag='power'):
    """
    Plot simulation results for power experiments (Fig. 3 equivalent).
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

    # --- Compute mean metrics for each Power-ratio ---
    power_ratio_all = res_table[:, 1]  # 2nd column = Power-ratio
    unique_power_ratio = np.unique(power_ratio_all)
    num_metrics = res_table.shape[1]

    res_mat_mean = np.zeros((len(unique_power_ratio), num_metrics))
    for idx, pr in enumerate(unique_power_ratio):
        mask = (power_ratio_all == pr)
        res_mat_mean[idx, :] = np.mean(res_table[mask, :], axis=0)

    power_ratio = unique_power_ratio
    res_mat_mean_no_ratio = res_mat_mean[:, 2:]  # Remove first two columns (Min Distance + Power-ratio)

    # --- Plotting ---
    line_styles = ["-", ":", "-.", "--", ":"]
    markers = ['x', 'o', 's', 'd', '|']
    style_counter = -1

    fig, axes = plt.subplots(2, 1, figsize=(8, 10))
    axes[0].set_title('Communication')
    axes[0].set_ylabel('Min Comm SINR')
    axes[1].set_title('Sensing')
    axes[1].set_ylabel('Target SNR')
    axes[1].set_xlabel('Communication Power Ratio (ρ)')

    num_cols = res_mat_mean_no_ratio.shape[1]

    for i in range(num_cols):
        if i % 2 == 0:  # odd MATLAB index (Comm)
            style_counter = max(0, (style_counter + 1) % len(line_styles))
            ax = axes[0]
        else:  # even MATLAB index (Sensing)
            ax = axes[1]

        ax.plot(power_ratio, res_mat_mean_no_ratio[:, i],
                linestyle=line_styles[style_counter],
                marker=markers[style_counter],
                label=legend_list[i + 2])  # shift index to match MATLAB
        ax.grid(True)

    for ax in axes:
        ax.legend()

    plt.tight_layout()
    plt.show()
