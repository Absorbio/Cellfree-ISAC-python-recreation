# sim_params.py

params = {
    # Antennas and APs
    'N_t': 16,         # Number of antennas per AP
    'M_t': 2,          # Number of APs
    'U': 5,            # Number of users
    'T': 1,            # Number of targets

    # Power settings
    'P': 1.0,          # Power per AP (W)
    'P_comm_ratio': [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99],  # Power ratio for communications

    # Bisection limits
    'bisect': {
        'low': 0.01,
        'high': 60.0,
        'tol': 1e-2
    },

    # Noise parameters
    'sigmasq_ue': 1.0,                 # UE receiver noise
    'sigmasq_radar_rcs': 0.1,          # Radar RCS variable
    'sigmasq_radar_receiver': 1.0,     # Radar receiver noise

    # Simulation repetitions
    'repetitions': 1000,

    # Geometry setup
    'geo': {
        'line_length': 100,
        'UE_y': 50,
        'target_y': 50,
        'min_dist': 0,
        'max_dist': 100
    }
}
