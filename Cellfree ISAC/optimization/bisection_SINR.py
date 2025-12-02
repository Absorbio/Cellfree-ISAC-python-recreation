import numpy as np

def bisection_SINR(low, high, tol, fun):
    """
    Bisection search to find the maximum feasible SINR.

    Parameters
    ----------
    low : float
        Lower bound of SINR
    high : float
        Upper bound of SINR
    tol : float
        Tolerance for stopping the bisection
    fun : callable
        Function handle that takes SINR value and returns (F_star, feasible)
        F_star : ndarray, beamforming solution
        feasible : bool, whether the SINR is feasible

    Returns
    -------
    F_star_all : ndarray
        Beamforming matrix corresponding to the largest feasible SINR
    feasible_SINR : float
        Maximum feasible SINR found
    """
    F_star_all = None
    feasible_SINR = None

    while (high - low) > tol:
        mid = (high + low) / 2
        F_star, feasible = fun(mid)

        if feasible:
            low = mid
            F_star_all = F_star
            feasible_SINR = mid
        else:
            high = mid
            if F_star_all is None:
                F_star_all = F_star

    return F_star_all, feasible_SINR
