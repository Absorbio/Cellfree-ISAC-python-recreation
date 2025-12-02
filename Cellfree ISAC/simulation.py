# simulation.py
import os
import numpy as np
from positions import generate_positions
from channels import LOS_channel, radar_LOS_channel
from beamforming import beamsteering, beam_nulling, beam_regularized_zeroforcing, opt_comm_SOCP_vec, opt_jsc_SDP, SDP_beam_extraction
from metrics import compute_metrics
from bisection import bisection_SINR

def simulation(params, output_filename):
    """
    Run the ISAC simulation for the given parameters and save results.
    """
    repetitions = params['repetitions']
    N_t = params['N_t']
    M_t = params['M_t']
    P_total = params['P']
    P_comm_ratios = params['P_comm_ratio']
    sigmasq_ue = params['sigmasq_ue']
    sigmasq_radar_rcs = params['sigmasq_radar_rcs']
    bisect = params['bisect']
    geo = params['geo']
    
    results = []

    for rep in range(repetitions):
        print(f"\n Repetition {rep+1}/{repetitions}")

        # Generate positions
        UE_pos, AP_pos, target_pos = generate_positions(
            params['T'], params['U'], M_t, geo['line_length'],
            geo['target_y'], geo['UE_y'], geo['min_dist'], geo['max_dist']
        )

        result_rep = {
            'P_comm_ratio': P_comm_ratios,
            'AP': AP_pos,
            'UE': UE_pos,
            'Target': target_pos,
            'power': []
        }

        # --- Channel generation ---
        H_comm = LOS_channel(AP_pos, UE_pos, N_t)
        # H_sensing = radar_LOS_channel(target_pos, AP_pos, AP_pos, N_t, N_t, sigmasq_radar_rcs)

        # --- Compute sensing beams ---
        sensing_angle, _ = np.array([]), np.array([])  # placeholders
        sensing_angle, _ = compute_angle_dist(AP_pos, target_pos)
        sensing_beamsteering = beamsteering(sensing_angle.T, N_t)  # (Target x M_t x N_t)

        # Conjugate BF - Power normalized
        F_sensing_CB_norm = sensing_beamsteering * np.sqrt(1/N_t)

        # Nullspace BF
        F_sensing_NS_norm = beam_nulling(H_comm, sensing_beamsteering)

        # --- Loop over power ratios ---
        for p_ratio in P_comm_ratios:
            P_comm = P_total * p_ratio
            P_sensing = P_total * (1 - p_ratio)

            F_sensing_CB = F_sensing_CB_norm * np.sqrt(P_sensing)
            F_sensing_NS = F_sensing_NS_norm * np.sqrt(P_sensing)

            power_results = []

            # --- NS Sensing + RZF Comm ---
            F_star_RZF = beam_regularized_zeroforcing(H_comm, P_comm, sigmasq_ue) * np.sqrt(P_comm)
            metrics_RZF = compute_metrics(H_comm, F_star_RZF, sigmasq_ue,
                                          sensing_beamsteering, F_sensing_NS, sigmasq_radar_rcs)
            metrics_RZF['name'] = 'NS+RZF'
            power_results.append(metrics_RZF)

            # --- NS Sensing + OPT Comm ---
            wrapped_objective = lambda gamma: opt_comm_SOCP_vec(H_comm, sigmasq_ue, P_comm, F_sensing_NS, gamma)
            F_star_SOCP_NS, SINR_min_SOCP_NS = bisection_SINR(bisect['low'], bisect['high'], bisect['tol'], wrapped_objective)
            metrics_NS_OPT = compute_metrics(H_comm, F_star_SOCP_NS, sigmasq_ue,
                                            sensing_beamsteering, F_sensing_NS, sigmasq_radar_rcs)
            metrics_NS_OPT['name'] = 'NS+OPT'
            metrics_NS_OPT['min_SINR_opt'] = SINR_min_SOCP_NS
            power_results.append(metrics_NS_OPT)

            # --- CB Sensing + OPT Comm ---
            wrapped_objective = lambda gamma: opt_comm_SOCP_vec(H_comm, sigmasq_ue, P_comm, F_sensing_CB, gamma)
            F_star_SOCP_CB, SINR_min_SOCP_CB = bisection_SINR(bisect['low'], bisect['high'], bisect['tol'], wrapped_objective)
            metrics_CB_OPT = compute_metrics(H_comm, F_star_SOCP_CB, sigmasq_ue,
                                            sensing_beamsteering, F_sensing_CB, sigmasq_radar_rcs)
            metrics_CB_OPT['name'] = 'CB+OPT'
            metrics_CB_OPT['min_SINR_opt'] = SINR_min_SOCP_CB
            power_results.append(metrics_CB_OPT)

            # --- JSC ---
            sens_streams = 1
            Q_jsc, feasible, F_jsc_SSNR = opt_jsc_SDP(H_comm, sigmasq_ue, SINR_min_SOCP_NS,
                                                      sensing_beamsteering, sens_streams,
                                                      sigmasq_radar_rcs, P_total)
            F_jsc_comm, F_jsc_sensing = SDP_beam_extraction(Q_jsc, H_comm)
            metrics_JSC = compute_metrics(H_comm, F_jsc_comm, sigmasq_ue,
                                          sensing_beamsteering, F_jsc_sensing, sigmasq_radar_rcs)
            metrics_JSC['feasible'] = feasible
            metrics_JSC['name'] = f'JSC+Q{sens_streams}'
            metrics_JSC['SSNR_opt'] = F_jsc_SSNR
            power_results.append(metrics_JSC)

            result_rep['power'].append(power_results)

        results.append(result_rep)

    # --- Save results ---
    output_folder = './output'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    np.save(os.path.join(output_folder, f'{output_filename}.npy'), results)
    print(f"Results saved to {output_folder}/{output_filename}.npy")

    return results
