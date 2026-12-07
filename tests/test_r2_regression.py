import numpy as np, pytest
from sparseldv_qa import select_points, graph_laplacian,reconstruct
@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_parameters(bad):
 h=np.ones((2,4,3),complex);x=np.arange(4)[:,None]
 with pytest.raises(ValueError): select_points(h,2,ridge=bad)
 with pytest.raises(ValueError): reconstruct(h[0,:2],np.array([0,1]),graph_laplacian(x,neighbors=2),alpha=bad)

from sparseldv_qa import evaluate_reconstruction, null_predictions
from sparseldv_qa.alternative_reconstruction import graph_operator, rbf_operator, pod_operator

def test_completed_field_and_nulls():
 h=np.array([[[1,2],[3,4],[5,6]],[[2,4],[6,8],[10,12]]],complex)
 t=2*h[0];s=np.array([0]);p=null_predictions(h,t[s],s)
 assert np.array_equal(p['zero'][s],t[s])
 assert np.array_equal(p['mean'][s],t[s])
 assert np.array_equal(p['mean'][1:],h.mean(0)[1:])
 m=evaluate_reconstruction(t,p['zero'],s)
 assert m['nrmse']==1 and np.isnan(m['median_frac'])
 assert np.isclose(m['full_field_nrmse'],np.linalg.norm(t[1:])/np.linalg.norm(t))
 assert m['absolute_error']==m['omitted_energy']

@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_alternative_parameters(bad):
 x=np.arange(9)[:,None];s=np.array([0,2]);h=np.ones((2,9,3),complex)
 with pytest.raises(ValueError): graph_operator(x,s,alpha=bad)
 with pytest.raises(ValueError): rbf_operator(x,s,length_scale_factor=bad)
 with pytest.raises(ValueError): rbf_operator(x,s,regularization=bad)
 with pytest.raises(ValueError): pod_operator(x,s,h,regularization=bad)

def test_asymmetric_synthetic_reference():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'examples'/'reproduce.py'
    spec=importlib.util.spec_from_file_location('synthetic_reference',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    _,_,train,truth,q,s,pred,k,m=mod.run()
    assert len(train)==7 and len(s)==12 and q[k]>0 and k not in s
    np.testing.assert_array_equal(s,[25,3,21,23,45,27,11,22,37,26,30,34])
    assert k==20
    assert np.isclose(m['nrmse'],0.652890322119796,rtol=1e-8)
    assert np.isclose(m['median_frac'],0.28386801461140987,rtol=1e-8)
