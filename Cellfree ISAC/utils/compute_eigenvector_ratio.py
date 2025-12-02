import numpy as np

def compute_eigenvector_ratio(Q_star, U):
    """
    Compute the sum of eigenvalues per stream and the ratio between
    communication and sensing streams.

    Parameters
    ----------
    Q_star : ndarray
        SDP solution, shape (M*N, M*N, S)
    U : int
        Number of communication streams

    Returns
    -------
    sum_eigenvalues : ndarray
        Sum of eigenvalues (trace) for each stream, shape (S,)
    ratio : float
        Ratio of min sum_eigenvalues for comm streams to max sum_eigenvalues for sensing streams
    """
    S = Q_star.shape[2]
    sum_eigenvalues = np.zeros(S)

    for s in range(S):
        sum_eigenvalues[s] = np.trace(Q_star[:, :, s])

    # Handle edge case if there are no sensing streams
    if U < S:
        ratio = np.min(sum_eigenvalues[:U]) / np.max(sum_eigenvalues[U:])
    else:
        ratio = np.inf  # or set to 1 if no sensing streams

    return sum_eigenvalues, ratio
