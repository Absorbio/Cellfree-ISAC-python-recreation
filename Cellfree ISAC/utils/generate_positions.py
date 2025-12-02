import numpy as np

def generate_positions(T, U, M_t, line_length, distance_target, distance_UE, min_dist, max_dist):
    """
    Generate random positions for APs, UEs, and targets for each repetition.

    Parameters
    ----------
    T : int
        Number of targets
    U : int
        Number of UEs
    M_t : int
        Number of APs
    line_length : float
        Length of the line along x-axis for random placement
    distance_target : float
        Fixed y-coordinate for targets
    distance_UE : float
        Fixed y-coordinate for UEs
    min_dist : float
        Minimum allowed distance between any UE and target
    max_dist : float
        Maximum allowed distance between any UE and target

    Returns
    -------
    UE_pos : ndarray
        UE positions, shape (U, 2)
    AP_pos : ndarray
        AP positions, shape (M_t, 2)
    target_pos : ndarray
        Target positions, shape (T, 2)
    """
    # AP positions: fixed x-coordinates [25, 75], y=0
    AP_pos = np.column_stack([np.array([25, 75]), np.zeros(M_t)])

    cur_min_dist = -1000

    while (cur_min_dist < min_dist) or (cur_min_dist > max_dist):
        # Random target positions along x, fixed y
        target_pos = np.column_stack([np.random.rand(T) * line_length,
                                      distance_target * np.ones(T)])
        # Random UE positions along x, fixed y
        UE_pos = np.column_stack([np.random.rand(U) * line_length,
                                  distance_UE * np.ones(U)])
        # Compute pairwise distances between UEs and targets
        _, distance = compute_angle_dist(UE_pos, target_pos)
        cur_min_dist = np.min(distance)

    return UE_pos, AP_pos, target_pos
