# run.py
from sim_params import params
from simulation import simulation
from plot_results_power import plot_results_power
from plot_results_dist import plot_results_dist
import copy

# --- Simulation for Fig. 3 (Power sweep) ---
output_file = 'power_data'
simulation(params, output_file)
plot_results_power(folder='output', selection_tag='power')

# --- Simulation for Fig. 4 (Fixed power ratio, varying target-UE distance) ---
params_dist = copy.deepcopy(params)  # fresh copy of parameters
params_dist['P_comm_ratio'] = [0.5]  # Fixed communications power ratio

for min_dist in range(0, 50, 5):  # 0,5,10,...45
    params_dist['geo']['min_dist'] = min_dist
    params_dist['geo']['max_dist'] = min_dist + 5
    output_file = f'dist_data{min_dist}'
    simulation(params_dist, output_file)

plot_results_dist(folder='output', selection_tag='dist')
