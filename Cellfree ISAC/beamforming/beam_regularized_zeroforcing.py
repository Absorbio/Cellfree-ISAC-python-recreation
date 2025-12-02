import numpy as np

def beam_regularized_zeroforcing(H, P_comm, sigmasq_comm, lambda_=None):
    """
    Regularized zero-forcing beamforming.

    Parameters
    ----------
    H : ndarray
        Communication channel matrix of shape (U, M, N)
        U = number of users, M = number of APs, N = antennas per AP
    P_comm : float
        Communication power per user or total power
    sigmasq_comm : float
        Noise power at UEs
    lambda_ : float, optional
        Regularization parameter. If None, default U*sigmasq/P_comm is used.

    Returns
    -------
    F : ndarray
        Regularized zero-forcing beamforming matrix of shape (U, M, N)
    """
    U, M, N = H.shape

    # Set default lambda if not provided
    if lambda_ is None:
        lambda_ = U * sigmasq_comm / P_comm

    # Reshape H to (U, M*N) for stacking
    H_stacked = H.reshape(U, -1)  # shape (U, M*N)

    # Compute RZF beamforming
    F_stacked = np.linalg.pinv(np.eye(U) * lambda_ + H_stacked @ H_stacked.conj().T) @ H_stacked

    # Reshape back to (U, M, N)
    F = F_stacked.reshape(U, M, N)

    # Normalize per UE
    F = beam_normalization(F, 'UE')

    return F
