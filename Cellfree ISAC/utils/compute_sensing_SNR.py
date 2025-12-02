import numpy as np

def compute_sensing_SNR(sigmasq_radar_rcs, sensing_beamsteering, F_comm, F_sensing):
    """
    Compute sensing SNR based on radar cross-section, beamsteering, and transmit beams.

    Parameters
    ----------
    sigmasq_radar_rcs : float
        Radar cross-section variance
    sensing_beamsteering : ndarray
        Beamsteering matrix, shape (T, M, N)
    F_comm : ndarray
        Communication beamforming matrix, shape (U, M, N)
    F_sensing : ndarray
        Sensing beamforming matrix, shape (S, M, N)

    Returns
    -------
    sensing_SNR : float
        Sensing SNR
    """
    # Stack communication and sensing streams
    stacked_beams_streams = np.concatenate([F_comm, F_sensing], axis=0)  # shape: streams x M x N

    # Element-wise multiplication with conjugate of sensing beamsteering
    beam_gain = stacked_beams_streams * np.conj(sensing_beamsteering)  # shape: streams x M x N

    # Sum over antennas and take squared magnitude
    per_beam_per_ap_gain = np.abs(np.sum(beam_gain, axis=2))**2  # shape: streams x M

    # Sum over all streams and APs
    sensing_tx_gain = np.sum(per_beam_per_ap_gain)

    # Scale with radar cross-section variance
    sensing_SNR = sensing_tx_gain * sigmasq_radar_rcs

    return sensing_SNR
