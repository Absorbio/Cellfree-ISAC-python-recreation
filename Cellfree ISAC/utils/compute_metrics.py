import numpy as np

def compute_metrics(H_comm, F_comm, sigmasq_ue, sensing_beamsteering, F_sensing, sigmasq_radar_rcs):
    """
    Compute key ISAC performance metrics: total power, SINR, min SINR, and SSNR.

    Parameters
    ----------
    H_comm : ndarray
        Communication channel matrix, shape (U, M, N)
    F_comm : ndarray
        Communication beamforming matrix, shape (U, M, N)
    sigmasq_ue : float
        Noise variance at UEs
    sensing_beamsteering : ndarray
        Sensing beamforming matrix
    F_sensing : ndarray
        Sensing beamforming matrix
    sigmasq_radar_rcs : float
        Radar cross-section variance

    Returns
    -------
    metric_struct : dict
        Dictionary with keys:
            'power' : total transmit power
            'SINR' : ndarray of SINR per UE
            'min_SINR' : minimum SINR across UEs
            'SSNR' : sensing SNR
    """
    metric_struct = {}

    # Total transmit power
    metric_struct['power'] = compute_power(F_comm) + compute_power(F_sensing)

    # Communication SINR
    metric_struct['SINR'] = compute_SINR(H_comm, F_comm, F_sensing, sigmasq_ue)
    metric_struct['min_SINR'] = np.min(metric_struct['SINR'])

    # Sensing SNR
    metric_struct['SSNR'] = compute_sensing_SNR(sigmasq_radar_rcs, sensing_beamsteering, F_comm, F_sensing)

    return metric_struct
