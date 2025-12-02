import numpy as np
import cvxpy as cp

def opt_comm_SOCP_vec(H_comm, sigmasq_comm, P_comm, F_sensing, gamma):
    """
    Optimize communication beamforming via SOCP for a given SINR target.

    Parameters
    ----------
    H_comm : ndarray
        Communication channel matrix of shape (U, M, N)
        U = number of users, M = number of APs, N = antennas per AP
    sigmasq_comm : float
        Noise variance at UEs
    P_comm : float
        Power budget per AP
    F_sensing : ndarray
        Sensing beamforming matrix, shape (T, M, N)
    gamma : float
        Target SINR

    Returns
    -------
    F_star : ndarray
        Optimized beamforming matrix of shape (U, M, N)
    feasible : bool
        Whether the optimization problem was feasible
    """
    U, M, N = H_comm.shape
    T = F_sensing.shape[0]

    # Reshape H_comm and F_sensing for vectorized constraints
    H_st = H_comm.reshape(U, -1)  # U x (M*N)
    F_sensing_st = F_sensing.reshape(T, -1)  # T x (M*N)

    # Construct D matrices for per-AP power constraints
    D = np.zeros((M, M*N, M*N))
    for m in range(M):
        diag_idx = np.arange(m, M*N, M)  # MATLAB indexing equivalent
        D[m, diag_idx[:, None], diag_idx] = np.eye(N)

    # CVXPY variable: complex F
    F = cp.Variable((U, M*N), complex=True)

    constraints = []

    # SINR constraints for each user
    for u in range(U):
        interference = cp.hstack([H_st[u, :] @ F.T, H_st[u, :] @ F_sensing_st.T, np.sqrt(sigmasq_comm)])
        lhs = cp.norm(interference, 2)
        rhs = cp.sqrt(1 + 1/gamma) * cp.real(H_st[u, :] @ F[u, :].H)
        constraints.append(lhs <= rhs)

    # Power constraints per AP
    for m in range(M):
        # F * D_m: size (U x M*N) @ (M*N x M*N) = (U x M*N)
        FD = F @ D[m]
        constraints.append(cp.sum_squares(cp.abs(FD)) <= P_comm)

    # Define problem: feasibility only (no objective)
    prob = cp.Problem(cp.Minimize(0), constraints)
    prob.solve(solver=cp.SCS, verbose=False)  # Can switch solver if desired

    # Check feasibility
    if prob.status == cp.OPTIMAL or prob.status == cp.OPTIMAL_INACCURATE:
        feasible = True
        F_star = np.array(F.value).reshape(U, M, N)
    else:
        feasible = False
        F_star = np.zeros((U, M, N), dtype=complex)

    return F_star, feasible
