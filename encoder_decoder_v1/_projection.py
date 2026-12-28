"""Unchanged weighted-PCA numerical implementation."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def type_distribution(labels, rho):
    labels = np.asarray(labels, dtype=str)
    names, codes, counts = np.unique(labels, return_inverse=True, return_counts=True)
    q = counts / len(labels)
    r = (1 - rho) * q + rho / len(names)
    return names, codes, counts, q, r

def fit_type_projection(matrix, labels, d, *, gamma=2., rho=.5, seed=0, tolerance=1e-10):
    x = matrix.astype(np.float64).tocsr()
    n, p = x.shape
    if len(labels) != n or not 0 < d < min(n, p):
        raise ValueError("Projection needs aligned labels and 0 < d < min(n, p)")
    names, codes, counts, q, r = type_distribution(labels, rho)
    means = np.vstack([np.asarray(x[codes == g].sum(axis=0)).ravel() / counts[g]
                       for g in range(len(names))])
    center = r @ means
    between = means - center
    cell_weights = r[codes] / counts[codes]

    def multiply(v):
        if v.ndim == 1:
            return (x.T @ (cell_weights * (x @ v))
                    - means.T @ (r * (means @ v))
                    + gamma * between.T @ (r * (between @ v)))
        return (x.T @ (cell_weights[:, None] * (x @ v))
                - means.T @ (r[:, None] * (means @ v))
                + gamma * between.T @ (r[:, None] * (between @ v)))

    op = LinearOperator((p, p), matvec=multiply, matmat=multiply, dtype=np.float64)
    values, vectors = eigsh(op, k=d, which="LA", tol=tolerance,
                            v0=np.random.default_rng(seed).standard_normal(p))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    if values[-1] <= max(tolerance, values[0] * 1e-12):
        raise ValueError("Insufficient projection rank; refusing undefined latent directions")
    # Fix signs solely for serialization/reproducibility, never for subspace tests.
    vectors *= np.where(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(d)] < 0, -1, 1)
    return center, vectors.T, values, {"labels": names.tolist(), "counts": counts.tolist(),
            "q": q.tolist(), "r": r.tolist(), "gamma": gamma, "rho": rho,
            "eigenvalue_meaning": "eigenvalues of W_r + gamma B_r; not ordinary explained variance",
            "eigensolver": "scipy eigsh linear operator, float64", "rank_policy": "error"}
