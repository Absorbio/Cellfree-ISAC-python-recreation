import numpy as np

def beam_matched_filter(H):
    """
    Matched filter beamforming.

    Parameters
    ----------
    H : ndarray
        Channel matrix (num_antennas x num_users).

    Returns
    -------
    F : ndarray
        Beamforming matrix after UE normalization.
    """
    F = H.copy()
    F = beam_normalization(F, mode='UE')
    return F
