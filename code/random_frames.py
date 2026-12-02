"""Random centred optimal frames of a prolate spheroid diag(a,1,...,1)B.

A frame is an orthonormal basis o_0..o_n of R^{n+1} of null vectors of Q = diag(tau A^{-1}, -1); then
z_i = G^{1/2} o_i with G = diag(tau A^{-1}, 1) is sqrt(beta_i) (u_i, 1). For each frame the simplex with vertices
p_i = A u_i is rebuilt from its vertices alone (incentre, inradius, normals), and the two sums of the speed bound
(Proposition 3.8 of the paper),
    max_i sum_{j != i} theta_ij |Pi_{t_j perp} u_i|   and   max_i sum_{j != i} theta_ij |u_i + lambda_* h_j t_j|,
are compared with kappa = 1/L_c."""
import numpy as np


def simplex_data(P):
    n = P.shape[1]
    G = np.linalg.inv(np.hstack([P, np.ones((n + 1, 1))]))
    grads = G[:n, :].T
    g = np.linalg.norm(grads, axis=1)
    r = 1.0 / g.sum()
    return r * g @ P, r, r * g, grads / g[:, None]


def null_unit(Q, basis, rng):
    """random unit null vector of Q restricted to span(basis) (orthonormal columns), trace of restriction zero"""
    Qb = basis.T @ Q @ basis
    k = Qb.shape[0]
    while True:
        x = rng.standard_normal(k); x /= np.linalg.norm(x)
        y = rng.standard_normal(k); y -= (y @ x) * x; y /= np.linalg.norm(y)
        qa, qb, qc = x @ Qb @ x, x @ Qb @ y, y @ Qb @ y
        if qa * qc < 0 or (qa == 0):
            break
    # (cos t x + sin t y)^T Qb (.) = qa c^2 + 2 qb c s + qc s^2 = 0 -> tan t root
    roots = np.roots([qc, 2 * qb, qa])
    tt = np.arctan(roots[np.isreal(roots)].real[rng.integers(0, 2) % len(roots[np.isreal(roots)])])
    v = np.cos(tt) * x + np.sin(tt) * y
    return basis @ v


def random_frame(n, a, rng):
    A = np.diag([a] + [1.0] * (n - 1))
    tau = 1.0 / np.trace(np.linalg.inv(A))
    Q = np.diag(list(tau * np.diag(np.linalg.inv(A))) + [-1.0])
    basis = np.eye(n + 1)
    O = []
    for k in range(n + 1):
        if basis.shape[1] == 1:
            o = basis[:, 0]
        else:
            o = null_unit(Q, basis, rng)
        O.append(o)
        # orthogonal complement of o inside span(basis)
        coeffs = basis.T @ o
        M = np.eye(basis.shape[1]) - np.outer(coeffs, coeffs)
        U, S, _ = np.linalg.svd(M)
        basis = basis @ U[:, :basis.shape[1] - 1]
    O = np.array(O).T
    Gh = np.diag(list(np.sqrt(tau * np.diag(np.linalg.inv(A)))) + [1.0])
    Z = Gh @ O
    Z = Z * np.sign(Z[-1, :])
    beta = Z[-1, :] ** 2
    U = (Z[:-1, :] / Z[-1, :]).T
    return A, tau, U, beta


def coefficient(A, tau, U, beta):
    n1 = len(beta)
    P = U @ A.T
    a = A[0, 0]
    mu = 1 - 1 / (a * a)
    h = tau / a
    lam = tau / (a * a * (1 - mu * h * h))                 # lambda_* of the paper
    H = np.array([np.linalg.norm(np.linalg.solve(A, u)) for u in U])
    T = np.array([np.linalg.solve(A, u) / hj for u, hj in zip(U, H)])
    left, middle = 0.0, 0.0
    for i in range(n1):
        s1, s2 = 0.0, 0.0
        for j in range(n1):
            if j == i:
                continue
            th = beta[j] * (1 - U[j] @ U[i])
            s1 += th * np.linalg.norm(U[i] - (U[i] @ T[j]) * T[j])
            s2 += th * np.linalg.norm(U[i] + lam * H[j] * T[j])
        left, middle = max(left, s1), max(middle, s2)
    return left, middle, P


rng = np.random.default_rng(20261130)
for n, a in ((3, 2.0), (3, 1.2), (4, 1.7), (5, 3.0)):
    b = 1 + (n - 1) * a
    Lc = np.sqrt(1 + 1 / (a * a * (b * b - 1)))
    worst1, worst2, order, err = 0.0, 0.0, 0.0, 0.0
    for _ in range(4000):
        A, tau, U, beta = random_frame(n, a, rng)
        s1, s2, P = coefficient(A, tau, U, beta)
        c, r, bb, u = simplex_data(P)
        err = max(err, np.linalg.norm(c), abs(r - tau), np.max(np.abs(bb - beta)))
        worst1, worst2, order = max(worst1, s1), max(worst2, s2), max(order, s1 - s2)
    print(f"n={n} a={a}: kappa=1/Lc={1/Lc:.9f}  over 4000 random frames: max left sum={worst1:.9f}"
          f"  max middle sum={worst2:.9f}  max(left-middle)={order:.1e}  frame rebuild err={err:.1e}")
