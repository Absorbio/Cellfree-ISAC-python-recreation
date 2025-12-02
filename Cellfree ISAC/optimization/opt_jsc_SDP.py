import numpy as np
import cvxpy as cp

def opt_jsc_SDP(H_comm, sigmasq_comm, gamma, sensing_beamsteering, sensing_streams, sigmasq_sens, P_all):
    """
    Joint sensing and communication optimization via SDP.

    Parameters
    ----------
    H_comm : ndarray
        Communication channel matrix, shape (U, M, N)
    sigmasq_comm : float
        Noise variance at UEs
    gamma : float
        Target SINR
    sensing_beamsteering : ndarray
        Sensing beamforming matrix
    sensing_streams : int
        Number of sensing streams
    sigmasq_sens : float
        Sensing noise variance
    P_all : float
        Per-AP power budget

    Returns
    -------
    F_star : ndarray
        Optimized SDP matrix, shape (M*N, M*N, num_streams)
    feasible : bool
        Whether the SDP problem was feasible
    SSNR_opt : float
        Optimized sensing SSNR
    """
    U, M, N = H_comm.shape
    H_st = H_comm.reshape(U, -1)  # shape (U, M*N)

    # Construct D matrices for per-AP power constraints
    D = np.zeros((M, M*N, M*N))
    for m in range(M):
        diag_idx = np.arange(m, M*N, M)
        D[m, diag_idx[:, None], diag_idx] = np.eye(N)

    # Sensing beam vector and outer product
    a = sensing_beamsteering.reshape(1, -1)  # shape (1, M*N)
    A = a.conj().T @ a  # outer product

    assert sensing_streams >= 0
    num_streams = U + sensing_streams

    # SDP variable: F[:, :, b] hermitian semidefinite
    F = cp.Variable((M*N, M*N, num_streams), hermitian=True)

    # Objective: sum over APs of trace(Dmt*A*Dmt*sum(F_streams)) * sigmasq_sens
    F_stream_sum = cp.sum(F, axis=2)
    obj_expr = 0
    for m_t in range(M):
        Dmt = D[m_t, :, :]
        obj_expr += cp.trace(Dmt @ A @ Dmt @ F_stream_sum)
    obj_expr *= sigmasq_sens

    constraints = []

    # SINR constraints per user
    for u in range(U):
        Q_u = np.outer(H_st[u, :].conj(), H_st[u, :])  # H_st(u,:)' * H_st(u,:)
        L_u = 0
        for b in range(num_streams):
            if b != u:
                L_u += cp.trace(Q_u @ F[:, :, b])
        # Real and imaginary parts constraints
        constraints.append(cp.real((1/gamma) * cp.trace(Q_u @ F[:, :, u]) - L_u) >= sigmasq_comm)
        constraints.append(cp.imag((1/gamma) * cp.trace(Q_u @ F[:, :, u]) - L_u) == 0)

    # Power constraints per AP
    for m_t in range(M):
        Dmt = D[m_t, :, :]
        constraints.append(cp.trace(Dmt @ F_stream_sum) <= P_all)

    # Define and solve SDP
    prob = cp.Problem(cp.Maximize(obj_expr), constraints)
    prob.solve(solver=cp.SCS, verbose=False)  # Can switch solver to GUROBI if available

    # Check feasibility
    if prob.status == cp.OPTIMAL or prob.status == cp.OPTIMAL_INACCURATE:
        feasible = True
        F_star = np.array(F.value)
        SSNR_opt = prob.value
    else:
        feasible = False
        F_star = np.zeros((M*N, M*N, num_streams), dtype=complex)
        SSNR_opt = 0

    return F_star, feasible, SSNR_opt
