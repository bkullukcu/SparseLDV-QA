"""Numerical graph baseline helpers; graph coverage is not physical identifiability."""
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components


def validated_graph(laplacian):
    """Validate a nonnegative-weight combinatorial Laplacian.

    Roundoff-level symmetry and row-sum errors are canonicalized using the
    edge weights. Check each row on its own scale, including weak components.
    """
    l = np.asarray(laplacian, float)
    if l.ndim != 2 or l.shape[0] != l.shape[1] or not len(l) or not np.isfinite(l).all():
        raise ValueError('finite square Laplacian required')
    off = l.copy()
    np.fill_diagonal(off, 0)
    if np.any(off > 0):
        raise ValueError('combinatorial Laplacian requires nonpositive off-diagonals')
    w = -off
    tol = 64 * np.finfo(float).eps * len(l)
    if np.any(np.abs(w-w.T) > tol*np.maximum(w,w.T)):
        raise ValueError('symmetric finite Laplacian required')
    w = .5*w + .5*w.T
    degree = w.sum(axis=1)
    diag = np.diag(l)
    if not np.isfinite(degree).all() or np.any(np.abs(diag-degree) > tol*np.maximum(np.abs(diag),degree)):
        raise ValueError('zero-row-sum combinatorial Laplacian required')
    canonical = np.diag(degree)-w
    n_components, labels = connected_components(w > 0, directed=False)
    return canonical, n_components, labels


def require_coverage(labels, n_components, indices):
    missing = np.setdiff1d(np.arange(n_components), labels[indices])
    if missing.size:
        raise ValueError(f'{missing.size} graph component(s) contain no observed point; place a sensor in every component')


def solve_observed_graph(l, labels, n_components, indices, quality, y, alpha):
    """Unshifted SPD solve plus constant-field diagnostic, no hidden ridge."""
    require_coverage(labels,n_components,indices)
    d = np.zeros(len(l))
    d[indices] = quality
    with np.errstate(over='ignore',invalid='ignore'):
        a = np.diag(d)+alpha*l
    if not np.isfinite(a).all():
        raise ValueError('nonfinite graph system')
    # This dense estimate is diagnostic, not a physical uncertainty bound.
    cond = float(np.linalg.cond(a))
    if not np.isfinite(cond) or cond > 1e12:
        warnings.warn(f'Ill-conditioned graph system (condition={cond:.3g}); physical inference not guaranteed',
                      RuntimeWarning, stacklevel=3)
    rhs = np.zeros((len(l), y.shape[1]+1), dtype=np.result_type(y,float))
    rhs[indices,:-1] = quality[:,None]*y
    rhs[:,-1] = d
    try:
        result = cho_solve(cho_factor(a,check_finite=True),rhs,check_finite=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError('graph system is not numerically positive definite') from exc
    if not np.isfinite(result).all():
        raise ValueError('nonfinite graph reconstruction')
    if np.max(np.abs(result[:,-1]-1)) > 1e-6:
        raise ValueError('partition-of-unity diagnostic failed')
    return result[:,:-1]
