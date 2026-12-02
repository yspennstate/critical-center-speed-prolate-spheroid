"""Axial optimal frame of the prolate spheroid diag(a,1,...,1)B (Lemma 3.5 of the paper), built from its vertices
alone: incentre, inradius, inward normals, the identities (18) and (19), the incentre velocity of the stopped-facet
motion, and the chart x' = (A - tau^2 A^{-1}) d. Then Lemma 3.7 on random simplices, by central differences."""
import numpy as np


def regular_simplex(m):
    # m+1 unit vectors in R^m with pairwise dot -1/m
    E = np.eye(m + 1) - 1.0 / (m + 1)
    U, S, _ = np.linalg.svd(E)
    W = U[:, :m] * S[:m]
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def simplex_data(P):
    n = P.shape[1]
    M = np.hstack([P, np.ones((n + 1, 1))])        # rows: vertex, 1
    G = np.linalg.inv(M)                          # column i: (grad lambda_i, const)
    grads = G[:n, :].T                            # grad lambda_i
    g = np.linalg.norm(grads, axis=1)
    r = 1.0 / g.sum()
    beta = r * g
    centre = beta @ P
    u = grads / g[:, None]                        # inward unit normals of facet opposite p_i
    return centre, r, beta, u


def run(n, a):
    A = np.diag([a] + [1.0] * (n - 1))
    tau = a / (1 + (n - 1) * a)
    b = 1 + (n - 1) * a
    Lc = np.sqrt(1 + 1 / (a * a * (b * b - 1)))
    h = tau / a
    e = np.zeros(n); e[0] = 1
    W = regular_simplex(n - 1)                    # n unit vectors in e-perp
    U = [e] + [-h * e + np.sqrt(1 - h * h) * np.concatenate([[0.0], w]) for w in W]
    U = np.array(U)
    P = U @ A.T
    on_ellipsoid = max(abs(np.linalg.norm(np.linalg.solve(A, p)) - 1) for p in P)
    c, r, beta, u = simplex_data(P)
    print(f"n={n} a={a}: tau={tau:.6f} r={r:.6f} |centre|={np.linalg.norm(c):.2e} on_ellipsoid_err={on_ellipsoid:.1e}")
    print("  inward normals equal u_i:", np.allclose(u, U, atol=1e-10))
    off = [U[i] @ P[j] + tau for i in range(n + 1) for j in range(n + 1) if i != j]
    print("  max |u_i.p_j + tau| (i!=j):", f"{max(abs(x) for x in off):.1e}")
    t = np.array([np.linalg.solve(A, x) / np.linalg.norm(np.linalg.solve(A, x)) for x in U])
    proj = [np.linalg.norm(e - (e @ t[j]) * t[j]) for j in range(1, n + 1)]
    print("  |Pi_{t_j perp} e| =", np.round(proj, 9), " 1/Lc =", round(1 / Lc, 9))
    theta = np.array([[beta[j] * (1 - U[j] @ U[i]) if j != i else 0 for j in range(n + 1)] for i in range(n + 1)])
    print("  theta_{i0}, i>=1:", np.round(theta[1:, 0], 9), " row sums:", np.round(theta.sum(1), 9))
    mu = 1 - 1 / (a * a)
    kappa = np.sqrt((1 - h * h) / (1 - mu * h * h))
    e18 = max([abs(theta[i, 0] - h) for i in range(1, n + 1)]
              + [abs(theta[i, j] - a * h) for i in range(1, n + 1) for j in range(1, n + 1) if i != j]
              + [abs(theta[0, j] - 1 / n) for j in range(1, n + 1)])
    hj2 = [np.linalg.norm(np.linalg.solve(A, U[j])) ** 2 for j in range(1, n + 1)]
    e19 = max([abs(x - (1 - mu * h * h)) for x in hj2]
              + [abs(e @ t[j] + h / (a * np.sqrt(1 - mu * h * h))) for j in range(1, n + 1)]
              + [abs(p - kappa) for p in proj])
    print(f"  (18) theta_i0=h, theta_ij=ah, theta_0j=1/n: max error {e18:.1e}")
    print(f"  (19) h_j^2=1-mu h^2, e.t_j=-h/(a sqrt(1-mu h^2)), |Pi e|=kappa: max error {e19:.1e};"
          f" kappa*Lc-1={kappa * Lc - 1:.1e}")
    # tangent velocities: vertex 0 still, others Lc * unit projection of e onto t_j-perp
    V = np.zeros_like(P)
    for j in range(1, n + 1):
        pe = e - (e @ t[j]) * t[j]
        V[j] = Lc * pe / np.linalg.norm(pe)
    print("  max vertex speed:", round(max(np.linalg.norm(v) for v in V), 9), " Lc:", round(Lc, 9))
    for eps in (1e-5, 1e-6):
        c1, r1, _, _ = simplex_data(P + eps * V)
        c2, r2, _, _ = simplex_data(P - eps * V)
        print(f"  eps={eps}: incentre derivative {np.round((c1 - c2) / (2 * eps), 6)}, radius derivative {(r1 - r2) / (2 * eps):.2e}")
    # general chart: V_j(d) = A(I - u_j u_j^T) d gives incentre derivative (A - tau^2 A^{-1}) d
    rng = np.random.default_rng(1)
    d = rng.standard_normal(n)
    Vd = np.array([A @ (d - U[j] * (U[j] @ d)) for j in range(n + 1)])
    eps = 1e-6
    c1, r1, _, _ = simplex_data(P + eps * Vd)
    c2, r2, _, _ = simplex_data(P - eps * Vd)
    pred = (A - tau * tau * np.linalg.inv(A)) @ d
    print("  chart: |x' - (A - tau^2 A^-1) d| =", f"{np.linalg.norm((c1 - c2) / (2 * eps) - pred):.1e}", f" s'={(r1 - r2) / (2 * eps):.1e}")
    if n == 3 and a == 2:
        print("  (2,1,1): tau == 2/5:", np.isclose(tau, 0.4), "  Lc^2 == 97/96:", np.isclose(Lc * Lc, 97 / 96))
    print("  Lc at a=1 equals n/sqrt(n^2-1):", np.isclose(np.sqrt(1 + 1 / (n * n - 1)), n / np.sqrt(n * n - 1)))


def incenter_derivative_check(n, seed):
    """Lemma 3.7 on a random simplex with random vertex velocities: the solution of
    u_i . v' - s' = sum_{k != i} theta_ik u_i . p_k'  against central differences of the incenter and inradius."""
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((n + 1, n))
    Pd = rng.standard_normal((n + 1, n))
    c, r, beta, u = simplex_data(P)
    theta = np.array([[beta[k] * (1 - u[k] @ u[i]) if k != i else 0 for k in range(n + 1)] for i in range(n + 1)])
    M = np.hstack([u, -np.ones((n + 1, 1))])
    rhs = np.array([sum(theta[i, k] * u[i] @ Pd[k] for k in range(n + 1) if k != i) for i in range(n + 1)])
    sol = np.linalg.solve(M, rhs)
    eps = 1e-6
    c1, r1, _, _ = simplex_data(P + eps * Pd)
    c2, r2, _, _ = simplex_data(P - eps * Pd)
    fd = np.concatenate([(c1 - c2) / (2 * eps), [(r1 - r2) / (2 * eps)]])
    print(f"Lemma 3.7, random simplex n={n}: |(v', s') - finite difference| = {np.linalg.norm(sol - fd):.1e}")


for n, a in ((3, 2.0), (4, 1.7), (5, 3.0)):
    run(n, a)
for n, seed in ((3, 11), (4, 12), (6, 13)):
    incenter_derivative_check(n, seed)
