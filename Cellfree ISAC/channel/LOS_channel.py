import numpy as np

def LOS_channel(x_pos, y_pos, x_ant):
    """
    Line-of-Sight (LOS) channel from x_pos to y_pos with given number of antennas.

    Parameters
    ----------
    x_pos : ndarray
        Transmitter position(s), shape (dim,) or (num_points, dim)
    y_pos : ndarray
        Receiver position(s), same shape as x_pos
    x_ant : int
        Number of antennas at the transmitter

    Returns
    -------
    H : ndarray
        LOS channel matrix of shape (y_pos.size, x_ant)
    """
    # Compute angle between transmitter and receiver
    angle, _ = compute_angle_dist(x_pos, y_pos)  # assuming Python version returns angle, distance

    # Beamsteering vector: expand angle into last dimension
    H = beamsteering(angle.T, x_ant)  # same as MATLAB: y by x

    return H
