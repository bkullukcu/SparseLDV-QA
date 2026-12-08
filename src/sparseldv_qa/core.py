"""Quality-aware spatial selection and complex graph reconstruction.

Arrays use (sample, point, frequency). Fit selection on training scans only.
A coherence value is a reliability descriptor, not an independent replicate.
"""
import numpy as np
from scipy.spatial.distance import cdist
from ._graph import validated_graph, require_coverage, solve_observed_graph

__all__ = ['complex_frac', 'quality_weights', 'graph_laplacian', 'select_points',
           'require_observed_component', 'reconstruct', 'group_splits', 'evaluate_reconstruction', 'null_predictions']


def complex_frac(a, b, axis=-1):
    """Squared complex correlation; zero-energy comparisons return NaN."""
    a, b = np.broadcast_arrays(np.asarray(a, complex), np.asarray(b, complex))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('FRFs must be finite')
    numerator = np.abs(np.sum(a.conj()*b, axis=axis))**2
    denominator = np.sum(abs(a)**2, axis=axis)*np.sum(abs(b)**2, axis=axis)
    return np.clip(np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float), where=denominator>0), 0, 1)


def quality_weights(coherence, floor=0.0):
    """Median coherence across all axes except point (axis 0); reject NaNs."""
    c = np.asarray(coherence, float)
    if c.ndim < 1 or not np.isfinite(c).all() or np.any((c<0)|(c>1)):
        raise ValueError('coherence must be finite in [0, 1], with points on axis 0')
    if not 0 <= floor < 1:
        raise ValueError('floor must be in [0, 1)')
    q = np.median(c.reshape(c.shape[0], -1), axis=1)
    return np.where(q >= floor, q, 0.)


def graph_laplacian(coordinates, neighbors=6):
    """Symmetric Gaussian k-nearest-neighbor graph; coordinate units cancel."""
    x = np.asarray(coordinates, float)
    if x.ndim != 2 or len(x)<3 or not np.isfinite(x).all():
        raise ValueError('finite (point, coordinate) array with >=3 points required')
    if len(np.unique(x,axis=0)) != len(x):
        raise ValueError('duplicate coordinates')
    if not isinstance(neighbors, (int,np.integer)) or not 1<=neighbors<len(x):
        raise ValueError('neighbors must be in [1, n_points-1]')
    d = cdist(x,x); order=np.argsort(d,axis=1)[:,1:neighbors+1]
    sigma=np.median(np.take_along_axis(d,order,axis=1))
    w=np.zeros_like(d); rows=np.arange(len(x))[:,None]
    w[rows,order]=np.exp(-0.5*(d[rows,order]/sigma)**2)
    w=np.maximum(w,w.T)
    return np.diag(w.sum(axis=1))-w


def select_points(training, count, quality=None, ridge=0.05, *, laplacian=None):
    """Greedy regularized log-determinant selection on complex response features.

    Each training sample is energy-normalized; features are point rows and
    real/imaginary sample-frequency columns. Quality scales rows by sqrt(q).
    Selection uses no held-out scan. Returned indices are ordered by selection.
    Optional laplacian enforces one positive-quality sensor per graph component;
    it does not guarantee conditioning or physical identifiability.
    """
    h=np.asarray(training,complex)
    if h.ndim!=3 or not np.isfinite(h).all():
        raise ValueError('training must be finite (sample, point, frequency)')
    n=h.shape[1]
    if not isinstance(count,(int,np.integer)) or not 1<=count<=n or not np.isfinite(ridge) or ridge<=0:
        raise ValueError('invalid count or ridge')
    q=np.ones(n) if quality is None else np.asarray(quality,float)
    if q.shape!=(n,) or not np.isfinite(q).all() or np.any((q<0)|(q>1)) or np.sum(q>0)<count:
        raise ValueError('quality must provide enough positive weights in [0,1]')
    labels=None
    if laplacian is not None:
        _, n_components, labels=validated_graph(laplacian)
        if len(labels)!=n:raise ValueError('Laplacian/training point mismatch')
        if count<n_components:raise ValueError('sensor budget cannot cover components')
        if len(np.unique(labels[q>0]))!=n_components:raise ValueError('component has no eligible sensor')
    norms=np.sqrt(np.mean(abs(h)**2,axis=(1,2),keepdims=True))
    if np.any(norms==0):raise ValueError('zero-energy training sample')
    a=(h/norms).transpose(1,0,2).reshape(n,-1)
    f=np.concatenate([a.real,a.imag],axis=1)*np.sqrt(q[:,None])
    k=f@f.T/f.shape[1]
    residual=k.copy(); chosen=[]
    # Schur complement updates equal greedy logdet gains for K_SS + ridge I.
    for _ in range(count):
        gain=np.diag(residual).copy();gain[q==0]=-np.inf;gain[chosen]=-np.inf
        if labels is not None:
            missing=np.setdiff1d(np.arange(n_components),labels[chosen])
            if count-len(chosen)==len(missing):gain[~np.isin(labels,missing)]=-np.inf
        j=int(np.argmax(gain));chosen.append(j)
        col=residual[:,j].copy();residual-=np.outer(col,col)/(ridge+residual[j,j])
    return np.asarray(chosen,int)


def require_observed_component(laplacian, indices):
    """Reject a component without a measured point, not a physical rank test."""
    l,n_components,labels=validated_graph(laplacian)
    s=np.asarray(indices)
    if s.ndim!=1 or s.dtype.kind not in 'iu' or not len(s) or np.any((s<0)|(s>=len(l))):
        raise ValueError('valid integer point indices required')
    require_coverage(labels,n_components,s)


def reconstruct(observed, indices, laplacian, alpha=0.1, quality=None):
    """Solve (D + alpha L) H = D H_obs for all frequency bins.

    Every component requires a positive-weight observation. The combinatorial
    Laplacian baseline has no diagonal shift; weak couplings may still make
    physical predictions unreliable. Warn on poor conditioning, reject a failed
    constant-field diagnostic, and never silently fill unobserved components.
    """
    y=np.asarray(observed,complex);s=np.asarray(indices)
    l,n_components,labels=validated_graph(laplacian)
    n=len(l)
    if s.ndim!=1 or s.dtype.kind not in 'iu' or len(np.unique(s))!=len(s) or np.any((s<0)|(s>=n)):
        raise ValueError('unique integer point indices required')
    if y.ndim!=2 or y.shape[0]!=len(s) or len(s)==0 or not np.isfinite(y).all() or not np.isfinite(alpha) or alpha<=0:
        raise ValueError('invalid observations or alpha')
    q=np.ones(len(s)) if quality is None else np.asarray(quality,float)
    if q.shape!=(len(s),) or not np.isfinite(q).all() or np.any((q<=0)|(q>1)):
        raise ValueError('observation quality must be in (0,1]')
    return solve_observed_graph(l,labels,n_components,s,q,y,alpha)


def group_splits(groups):
    """Leave-one-group-out indices: a scan's resonance windows stay together."""
    g=np.asarray(groups)
    if g.ndim!=1 or len(np.unique(g))<2:raise ValueError('at least two groups required')
    for key in np.unique(g):yield np.flatnonzero(g!=key),np.flatnonzero(g==key)


def evaluate_reconstruction(truth,prediction,observed_indices):
    """Score omitted points and completed-field NRMSE (exact observations assumed).

    Absolute error and omitted truth norm expose denominator changes. The
    completed-field metric assumes prediction is replaced by truth on observed
    points, and is intended for retrospective subsampling only.
    """
    a,b=np.asarray(truth,complex),np.asarray(prediction,complex)
    if a.shape!=b.shape or a.ndim!=2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('matching finite (point,frequency) arrays required')
    s=np.asarray(observed_indices)
    if s.dtype.kind not in 'iu' or np.any((s<0)|(s>=len(a))):raise ValueError('invalid indices')
    mask=np.ones(len(a),bool);mask[s]=False
    if not mask.any():raise ValueError('no unmeasured points remain')
    den=np.linalg.norm(a[mask])
    if den==0:raise ValueError('zero-energy truth')
    err=np.linalg.norm(a[mask]-b[mask]); c=complex_frac(a[mask],b[mask])
    return {'nrmse':float(err/den),
            'median_frac':float(np.nanmedian(c)) if np.isfinite(c).any() else float('nan'),
            'unmeasured_points':int(mask.sum()),
            'full_field_nrmse':float(err/np.linalg.norm(a)),
            'absolute_error':float(err), 'omitted_energy':float(den)}

def null_predictions(training, observed, indices):
    """Zero-fill and training-mean fields, with identical measured observations.

    Only training scans and measured observations may be supplied.
    """
    h=np.asarray(training,complex); y=np.asarray(observed,complex); s=np.asarray(indices)
    if h.ndim!=3 or not all(h.shape) or not np.isfinite(h).all():
        raise ValueError('finite nonempty training tensor required')
    if s.ndim!=1 or s.dtype.kind not in 'iu' or not len(s) or len(np.unique(s))!=len(s) or np.any((s<0)|(s>=h.shape[1])):
        raise ValueError('unique valid indices required')
    if y.shape!=(len(s),h.shape[2]) or not np.isfinite(y).all():
        raise ValueError('invalid observations')
    zero=np.zeros(h.shape[1:],complex); mean=h.mean(axis=0)
    zero[s]=y; mean[s]=y
    return {'zero':zero,'mean':mean}
