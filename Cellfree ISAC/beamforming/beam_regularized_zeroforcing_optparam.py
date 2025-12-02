import numpy as np

def beam_regularized_zeroforcing_optparam(H_comm, P_comm, F_sensing, P_sensing, sigmasq_ue,
                                          lambda_min, lambda_max, num_lambda):
    """
    Optimized regularized zero-forcing beamforming with lambda parameter search.

    Parameters
    ----------
    H_comm : ndarray
        Communication channel matrix (N_antennas x M_APs x U_users)
    P_comm : ndarray or float
        Communication power allocation
    F_sensing : ndarray
        Sensing beamforming matrix
    P_sensing : ndarray or float
        Sensing power allocation
    sigmasq_ue : float
        Noise power at the UEs
    lambda_min : float
        Minimum regularization parameter
    lambda_max : float
        Maximum regularization parameter
    num_lambda : int
        Number of candidate lambda values for search

    Returns
    -------
    F : ndarray
        Optimized regularized zero-forcing beamforming matrix
    """
    
    # Evaluation function for SINR, given a candidate lambda
    eval_fun = lambda lam: compute_SINR(H_comm, lam, P_comm, F_sensing, P_sensing, sigmasq_ue)
    
    # Function to compute RZF beamforming for a given lambda
    f_rzf_fun = lambda lam: beam_regularized_zeroforcing(H_comm, P_comm, sigmasq_ue, lam)
    
    # Perform linear search over lambda to find the optimal one
    opt_lambda = linear_parameter_search(eval_fun, f_rzf_fun, lambda_min, lambda_max, num_lambda)
    
    # Compute final RZF beamforming with optimal lambda
    F = f_rzf_fun(opt_lambda)
    return F
