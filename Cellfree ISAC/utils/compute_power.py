import numpy as np

def compute_power(F):
    """
    Compute total transmit power of a beamforming matrix.

    Parameters
    ----------
    F : ndarray
        Beamforming matrix of shape (U, M, N) or (T, M, N)

    Returns
    -------
    power : float
        Total power summed over all dimensions
    """
    # Sum of squared magnitudes over last dimension (antennas) and second (APs)
    power = np.sum(np.abs(F)**2)
    return power
