"""Deterministic contracts for complex-FRF sensor selection.

All signals below are synthetic; held-out arrays are never passed to selection.
"""
import numpy as np

from sparseldv_qa import select_points


def _training():
    rng = np.random.default_rng(20261123)
    real = rng.normal(size=(3, 7, 9))
    imaginary = rng.normal(size=(3, 7, 9))
    return real + 1j * imaginary


def test_global_complex_phase_and_gain_do_not_change_selection():
    training = _training()
    baseline = select_points(training, count=4)
    transformed = training * (2.75 * np.exp(1j * 0.73))
    np.testing.assert_array_equal(select_points(transformed, count=4), baseline)


def test_pipeline_holdout_perturbation_preserves_training_selection(tmp_path, monkeypatch):
    """Run the actual grouped benchmark twice, not just a disconnected array."""
    import importlib.util
    from pathlib import Path

    script=Path(__file__).resolve().parents[1]/"examples"/"benchmark_real_frf.py"
    spec=importlib.util.spec_from_file_location("benchmark_real_frf_leakage",script)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng=np.random.default_rng(20261208)
    xy=np.array([(i,j) for i in range(3) for j in range(3)],float)
    h=rng.normal(size=(6,9,9))+1j*rng.normal(size=(6,9,9))
    groups=np.repeat(["a","b","c"],2)
    selected=[]; reconstructions=[]
    original_select=module.select_points
    original_reconstruct=module.reconstruct

    def capture_selection(training,count,*args,**kwargs):
        ids=original_select(training,count,*args,**kwargs)
        selected.append((training.copy(),ids.copy()))
        return ids

    def capture_reconstruction(observed,indices,laplacian,*args,**kwargs):
        reconstructions.append((indices.copy(),kwargs.get("alpha",.1)))
        return original_reconstruct(observed,indices,laplacian,*args,**kwargs)

    monkeypatch.setattr(module,"select_points",capture_selection)
    monkeypatch.setattr(module,"reconstruct",capture_reconstruction)

    def run(data,name):
        source=tmp_path/f"{name}.npz"
        np.savez(source,frf=data,coordinates=xy,group_ids=groups)
        return module.run(source,tmp_path/name,counts=(3,),seed=7)

    before=run(h,"before")
    train0,ids0=selected[0]
    recon0=reconstructions[0]
    assert len(selected)==3
    np.testing.assert_array_equal(train0,h[groups!="a"])
    changed=h.copy()
    omitted=np.setdiff1d(np.arange(h.shape[1]),ids0)
    # Modify only unobserved values of the first held-out group; preserve inputs
    # to its reconstruction. Other outer folds legitimately train on this data.
    changed[np.ix_(np.flatnonzero(groups=="a"),omitted,np.arange(h.shape[2]))]*=1e6
    selected.clear();reconstructions.clear()
    after=run(changed,"after")
    np.testing.assert_array_equal(selected[0][0],train0)
    np.testing.assert_array_equal(selected[0][1],ids0)
    np.testing.assert_array_equal(reconstructions[0][0],recon0[0])
    assert reconstructions[0][1]==recon0[1]==.1  # fixed, not tuned by this pipeline
    a=before.loc[(before.group=="a")&(before.method=="logdet"),"nrmse"]
    b=after.loc[(after.group=="a")&(after.method=="logdet"),"nrmse"]
    assert len(a)==len(b)==2
    assert not np.allclose(a.to_numpy(),b.to_numpy())


def test_zero_quality_points_are_never_selected():
    training = _training()
    quality = np.array([1.0, 0.0, 0.8, 0.0, 0.7, 0.6, 0.9])
    chosen = select_points(training, count=4, quality=quality)
    assert len(chosen) == len(set(chosen.tolist())) == 4
    assert set(chosen).isdisjoint({1, 3})
