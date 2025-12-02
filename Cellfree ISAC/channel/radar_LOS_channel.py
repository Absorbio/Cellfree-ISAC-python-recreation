import numpy as np

def radar_LOS_channel(target_pos, TX_pos, RX_pos, TX_ant, RX_ant, sigmasq_RCS):
    """
    Radar LoS channel generation.
    The outer product of LoS beamsteering vectors is multiplied with RCS.

    Parameters
    ----------
    target_pos : ndarray
        Target positions, shape (T, dim)
    TX_pos : ndarray
        Transmitter positions, shape (M_t, dim)
    RX_pos : ndarray
        Receiver positions, shape (M_r, dim)
    TX_ant : int
        Number of antennas at transmitter
    RX_ant : int
        Number of antennas at receiver
    sigmasq_RCS : float
        Radar cross-section variance

    Returns
    -------
    H : ndarray
        Radar LoS channel, shape (T, M_t, M_r, TX_ant, RX_ant)
    """
    T = target_pos.shape[0]
    M_t = TX_pos.shape[0]
    M_r = RX_pos.shape[0]

    # TX to target beamsteering
    angle, _ = compute_angle_dist(TX_pos, target_pos)  # shape (T, M_t)
    H_tx = beamsteering(angle.T, TX_ant)  # shape (T, M_t, TX_ant)
    H1 = H_tx.reshape(T, M_t, 1, TX_ant, 1)  # expand dims like MATLAB

    # Target to RX beamsteering
    angle, _ = compute_angle_dist(target_pos, RX_pos)  # shape (T, M_r)
    H_rx = beamsteering(angle, RX_ant)  # shape (T, M_r, RX_ant)
    H2 = H_rx.reshape(T, 1, M_r, 1, RX_ant)

    # Radar cross-section (RCS)
    RCS = np.random.randn(T, M_t, M_r, 1, 1) * np.sqrt(sigmasq_RCS)

    # Outer product and RCS multiplication
    H = H1 * H2 * RCS

    return H
