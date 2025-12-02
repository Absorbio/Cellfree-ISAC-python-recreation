# load_results.py
import os
import numpy as np
from compute_angle_dist import compute_angle_dist  # ensure you have this function

def load_results(folder, selection_tag, params):
    """
    Load simulation results from .npy files in the folder.
    
    Returns:
        res_table: 2D list [num_entries x num_metrics]
        legend_list: list of column names
    """
    res_table = []
    legend_list = []

    for filename in os.listdir(folder):
        if selection_tag in filename and filename.endswith('.npy'):
            results = np.load(os.path.join(folder, filename), allow_pickle=True)
            results = results.tolist()  # convert from array of dicts to list of dicts

            num_samples = len(results)
            num_power = len(results[0]['power'])

            for rep in range(num_samples * num_power):
                res_idx = rep // num_power
                p_i = rep % num_power
                if p_i == 0 and rep != 0:
                    p_i = num_power - 1

                s = results[res_idx]
                entry = []

                # Min UE-Target distance
                _, distance = compute_angle_dist(s['UE'], s['Target'])
                entry.append(np.min(distance))

                # Power ratio
                entry.append(params['P_comm_ratio'][p_i])

                # Metrics for each solution
                for sol in s['power'][p_i]:
                    entry.append(sol['min_SINR'])
                    entry.append(sol['SSNR'])

                res_table.append(entry)

            # Build legend list (header names)
            table_headers = ['Min UE-Target Distance', 'Power-ratio']
            first_sample = results[0]['power'][0]
            for sol in first_sample:
                table_headers.append(f"{sol['name']}-Comm")
                table_headers.append(f"{sol['name']}-Sensing")
            legend_list = table_headers

    return res_table, legend_list
