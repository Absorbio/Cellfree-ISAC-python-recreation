import numpy as np

def beam_nulling(H_comm, sensing_beamsteering):
    """
    Project sensing beams into the null-space of communication channels.

    Parameters
    ----------
    H_comm : ndarray
        Communication channel matrix of shape (N, M, U)
        N = antennas per AP, M = number of APs, U = number of users
    sensing_beamsteering : ndarray
        Sensing beamsteering matrix of shape (T, M, N)
        T = number of sensing beams, M = number of APs, N = antennas

    Returns
    -------
    F_sensing : ndarray
        Sensing beams projected to the null-space of communication channels, normalized
    """
    T, M, N = sensing_beamsteering.shape
    F_sensing = np.zeros((T, M, N), dtype=complex)

    for m in range(M):
        H_null = H_comm[:, m, :].T  # shape (U, N) in MATLAB notation
        for t in range(T):
            s = sensing_beamsteering[t, m, :].reshape(N, 1)  # column vector
            # Null-space projection: (I - H * (H^H H)^(-1) H^H) * s
            proj_matrix = np.eye(N) - H_null.conj().T @ np.linalg.pinv(H_null @ H_null.conj().T) @ H_null
            F_sensing[t, m, :] = (proj_matrix @ s).flatten()

    # Normalize the power per UE
    F_sensing = beam_normalization(F_sensing, 'UE')
    return F_sensing
