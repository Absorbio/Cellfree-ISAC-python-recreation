import numpy as np

def compute_SINR(H_comm, F_comm, F_sensing, sigmasq_ue):
    """
    Compute per-UE SINR for communication under sensing interference.

    Parameters
    ----------
    H_comm : ndarray
        Communication channel, shape (U, M_t, N_t)
    F_comm : ndarray
        Communication beamforming, shape (U, M_t, N_t)
    F_sensing : ndarray
        Sensing beamforming, shape (S, M_t, N_t)
    sigmasq_ue : float
        UE noise variance

    Returns
    -------
    SINR : ndarray
        SINR per user, shape (U,)
    """
    U, M_t, N_t = H_comm.shape

    # Desired communication signal power per UE
    comm_signal_pow = np.abs(np.sum(np.conj(H_comm) * F_comm, axis=(2, 1)))**2  # shape: (U,)

    # Expand dimensions for interference computation
    H_comm_exp = H_comm.reshape(U, 1, M_t, N_t)  # (U,1,M,N)
    F_comm_exp = F_comm.reshape(1, U, M_t, N_t)  # (1,U,M,N)

    # Total received power from all streams
    sum_pow = np.sum(np.abs(np.sum(np.sum(np.conj(H_comm_exp) * F_comm_exp, axis=3), axis=2))**2, axis=1)  # shape: (U,)

    # Sensing interference
    sensing_interference = 0
    for s in range(F_sensing.shape[0]):
        sensing_interference += np.abs(np.sum(np.conj(H_comm) * F_sensing[s, :, :], axis=(2, 1)))**2  # shape: (U,)

    # SINR per UE
    SINR = comm_signal_pow / (sum_pow - comm_signal_pow + sensing_interference + sigmasq_ue)

    return SINR
