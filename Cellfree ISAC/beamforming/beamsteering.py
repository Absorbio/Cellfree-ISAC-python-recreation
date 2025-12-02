import numpy as np

def beamsteering(theta, num_ant, lambda_=0.5):
    """
    2D Beamsteering function.

    Parameters
    ----------
    theta : ndarray or float
        Angle(s) in radians. Can be any shape.
    num_ant : int
        Number of antennas.
    lambda_ : float, optional
        Antenna spacing ratio. Default is 0.5 (lambda/2 spacing).

    Returns
    -------
    a_theta : ndarray
        Beamsteering vector, expanded along the last dimension.
        Shape: theta.shape + (num_ant,)
    """
    theta = np.asarray(theta)
    dim = theta.ndim

    # Create antenna indices and reshape for broadcasting
    k = np.arange(num_ant).reshape((1,) * dim + (num_ant,))

    # Compute beamsteering vector with broadcasting
    a_theta = np.exp(1j * 2 * np.pi * lambda_ * k * np.cos(theta[..., np.newaxis]))

    return a_theta
