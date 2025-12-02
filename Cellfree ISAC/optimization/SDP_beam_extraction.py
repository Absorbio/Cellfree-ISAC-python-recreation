import numpy as np

def SDP_beam_extraction(F_star, H_comm):
    """
    Extract communication and sensing beams from SDP solution using rank-1 approximation.

    Parameters
    ----------
    F_star : ndarray
        SDP solution matrix, shape (M*N, M*N, S)
    H_comm : ndarray
        Communication channel, shape (U, M, N)

    Returns
    -------
    F_star_comm : ndarray
        Communication beamforming matrix, shape (U, M, N)
    F_star_sensing : ndarray
        Sensing beamforming matrix, shape (max(S-U,1), M, N)
    """
    U, M, N = H_comm.shape
    S = F_star.shape[2]

    F_star_comm = np.zeros((U, M, N), dtype=complex)
    H_comm_stacked = H_comm.reshape(U, -1)  # shape (U, M*N)
    F_comm_sum = 0

    # Extract communication beams (rank-1 approx)
    for u in range(U):
        Q_u = F_star[:, :, u].T  # transpose as in MATLAB
        h_u = H_comm_stacked[u, :].reshape(-1, 1)  # column vector
        scalar = 1 / np.sqrt(np.real(h_u.conj().T @ Q_u @ h_u))
        f_u = scalar * (Q_u @ h_u)  # column vector
        F_star_comm[u, :, :] = f_u.reshape(M, N)
        F_u_hat = f_u @ f_u.conj().T
        F_comm_sum += F_u_hat

    # Extract sensing beams
    F_star_sensing = np.zeros((max(S-U, 1), M, N), dtype=complex)

    if S > U:
        F_star_sum = np.sum(F_star, axis=2).T  # sum over streams and transpose
        F_sens_sum = F_star_sum - F_comm_sum
        eigenvals, eigenvecs = np.linalg.eigh(F_sens_sum)
        # Sort eigenvalues descending
        order = np.argsort(eigenvals)[::-1]
        lambda_sorted = eigenvals[order]
        eigenvec_sorted = eigenvecs[:, order]
        for s in range(U, S):
            vec = np.sqrt(lambda_sorted[s - U]) * eigenvec_sorted[:, s - U]
            F_star_sensing[s - U, :, :] = vec.reshape(1, M, N)

    return F_star_comm, F_star_sensing
