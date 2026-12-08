"""Closed-form regression fixtures for the unshifted graph baseline."""
import numpy as np
import pytest

from sparseldv_qa.core import reconstruct, select_points, graph_laplacian
from sparseldv_qa.alternative_reconstruction import graph_operator


@pytest.mark.parametrize('weight',[1e-8,1e-14,1e-22])
def test_weak_edge_constant_field(weight):
    l=weight*np.array([[1.,-1.],[-1.,1.]])
    if weight<1e-12:
        with pytest.warns(RuntimeWarning,match='Ill-conditioned'):
            p=reconstruct([[1+2j]],[0],l)
    else:
        p=reconstruct([[1+2j]],[0],l)
    np.testing.assert_allclose(p, np.full((2,1),1+2j), rtol=0,atol=1e-12)


def test_weighted_two_node_closed_form():
    w,alpha,q0,q1=.8,.2,.3,.9
    y0,y1=1+2j,3-4j
    t=alpha*w
    det=q0*q1+t*(q0+q1)
    expected=np.array([((q1+t)*q0*y0+t*q1*y1)/det,
                       (t*q0*y0+(q0+t)*q1*y1)/det])
    p=reconstruct([[y0],[y1]],[0,1],w*np.array([[1.,-1.],[-1.,1.]]),alpha,[q0,q1])
    np.testing.assert_allclose(p[:,0],expected,atol=1e-12,rtol=0)


def test_coverage_with_low_amplitude_component():
    l=np.array([[1,-1,0,0],[-1,1,0,0],[0,0,1,-1],[0,0,-1,1]],float)
    h=np.ones((3,4,8),complex);h[:,2:]*=.01
    ids=select_points(h,2,laplacian=l)
    assert np.any(ids<2) and np.any(ids>=2)
    with pytest.raises(ValueError,match='budget'):
        select_points(h,1,laplacian=l)
    with pytest.raises(ValueError,match='no eligible'):
        select_points(h,2,[1,1,0,0],laplacian=l)


def test_connected_coverage_preserves_layout_and_operator():
    x=np.arange(8)[:,None]
    l=graph_laplacian(x,neighbors=2)
    h=np.random.default_rng(42).normal(size=(3,8,7))+1j
    s=select_points(h,3)
    np.testing.assert_array_equal(s,select_points(h,3,laplacian=l))
    np.testing.assert_allclose(graph_operator(x,s,neighbors=2)@h[0,s],
                               reconstruct(h[0,s],s,l),atol=1e-12,rtol=1e-12)


def test_signed_psd_and_weak_component_invalid_diagonal():
    # PSD and zero row sums alone do not ensure a combinatorial Laplacian.
    v=np.array([1.,1.,-2.])
    with pytest.raises(ValueError,match='nonpositive'):
        reconstruct([[1j]],[0],np.outer(v,v))
    l=np.array([[1.,-1.,0.],[-1.,1.,0.],[0.,0.,1e-18]])
    with pytest.raises(ValueError,match='zero-row-sum'):
        reconstruct([[1j],[2j]],[0,2],l)
