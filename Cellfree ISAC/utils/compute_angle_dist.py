import numpy as np

def compute_angle_dist(pos1, pos2):
    """
    Compute 2D angles and Euclidean distances between each pair of positions.

    Parameters
    ----------
    pos1 : ndarray
        Array of positions, shape (M, 2)
    pos2 : ndarray
        Array of positions, shape (N, 2)

    Returns
    -------
    angle : ndarray
        Angle from each pos1 to each pos2, shape (M, N), in radians
    euc_dist : ndarray
        Euclidean distance between each pair, shape (M, N)
    """
    pos1 = np.asarray(pos1)
    pos2 = np.asarray(pos2)

    # Input validation
    assert pos1.ndim == 2 and pos1.shape[1] == 2
    assert pos2.ndim == 2 and pos2.shape[1] == 2

    M = pos1.shape[0]
    N = pos2.shape[0]

    # Broadcast difference
    a = pos1.reshape(M, 1, 2)  # (M, 1, 2)
    b = pos2.reshape(1, N, 2)  # (1, N, 2)
    dist_vec = b - a  # shape (M, N, 2)

    # Euclidean distance
    euc_dist = np.sqrt(np.sum(dist_vec**2, axis=2))

    # Angle from pos1 to pos2
    angle = np.arctan2(dist_vec[:, :, 1], dist_vec[:, :, 0])  # shape (M, N)

    return angle, euc_dist
