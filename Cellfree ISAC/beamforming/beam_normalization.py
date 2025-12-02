import numpy as np

def beam_normalization(F, type_):
    """
    Normalize the beamforming matrix.

    Parameters
    ----------
    F : ndarray
        Beamforming matrix of shape (A, B, C)
        where A = antennas, B = users, C = something else (e.g., beams)
    type_ : str
        'AP' or 'UE' normalization type.

    Returns
    -------
    F : ndarray
        Normalized beamforming matrix.
    """
    F = F.copy()
    A, B, C = F.shape

    if type_ == 'AP':
        # Sum of squared magnitudes over antenna (axis=0) and third dim (axis=2)
        norm = np.sum(np.abs(F)**2, axis=(0, 2), keepdims=True)  # shape (1, B, 1)
    elif type_ == 'UE':
        # Sum of squared magnitudes over third dimension
        norm = np.sum(np.abs(F)**2, axis=2, keepdims=True)       # shape (A, B, 1)
        norm = norm * A  # MATLAB multiplies by A to scale UE power
    else:
        raise ValueError("Beam normalization type is not defined!")

    F = F / np.sqrt(norm)
    return F
