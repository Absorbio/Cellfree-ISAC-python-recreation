import numpy as np

def linear_parameter_search(eval_fun, f_fun, lambda_min, lambda_max, num_lambda):
    """
    Linearly search over lambda values to find the optimal parameter.

    Parameters
    ----------
    eval_fun : callable
        Function handle to evaluate the performance metric (e.g., SINR) for a given lambda.
        Signature: eval_fun(lambda) -> float
    f_fun : callable
        Function handle to compute the beamforming matrix for a given lambda.
        Signature: f_fun(lambda) -> ndarray
    lambda_min : float
        Minimum value of lambda to search
    lambda_max : float
        Maximum value of lambda to search
    num_lambda : int
        Number of lambda points to evaluate

    Returns
    -------
    opt_lambda : float
        Lambda value that maximizes eval_fun
    """
    # Create linearly spaced lambda values
    lambda_list = np.linspace(lambda_min, lambda_max, num_lambda)

    best_metric = -np.inf
    opt_lambda = lambda_list[0]

    # Evaluate each lambda
    for lam in lambda_list:
        metric = eval_fun(lam)
        if metric > best_metric:
            best_metric = metric
            opt_lambda = lam

    return opt_lambda
