"""Pruebas de consistencia matemática, API, dimensión alta y degeneraciones.
Ejecutar: pytest -q test_medidas_complejidad_embeddings.py
"""
import numpy as np
import pytest
from medidas_complejidad_embeddings import (
    spectral_measures,compute_graph_measures,compute_lda_measures,
    compute_all_measures,preprocess_embeddings
)


def test_spectrum_dos_clases_exactamente():
    for w in (0.,0.2,1.):
        r=spectral_measures([0.,2*w])
        assert np.isclose(r['CSG'],w)
        assert np.isclose(r['AULS'],w)
        assert np.isclose(r['cmsAULS'],w*w)


def test_spectrum_multiclase_reproduce_formulas_pycolvis():
    lam=np.array([0.,0.1,0.7,1.3,2.])
    r=spectral_measures(lam)
    factors=len(lam)-np.arange(len(lam)-1)
    a=np.diff(lam)/factors
    b=(lam[1:]**2-lam[:-1]**2)/(2*factors)
    assert np.isclose(r['AULS'],np.sum(a))
    assert np.isclose(r['CSG'],np.maximum.accumulate(a).sum())
    assert np.isclose(r['cmsAULS'],np.maximum.accumulate(b).sum())
    assert not np.isclose(spectral_measures(lam,auls_definition='trapezoid')['AULS'],r['AULS'])


def test_csg_graph_valid_and_symmetric():
    rng=np.random.default_rng(4)
    X=np.vstack([rng.normal(0,1,(30,3)),rng.normal(1,1,(30,3)),rng.normal(2,1,(30,3))])
    y=np.repeat([0,1,2],30)
    r=compute_graph_measures(X,y,M=15,k=3,random_state=3)
    assert (0<=r['CSG'] and 0<=r['AULS'] and 0<=r['cmsAULS'])
    assert np.allclose(r['W'],r['W'].T)
    assert np.allclose(r['L'].sum(axis=1),0)
    assert np.all(r['eigenvalues']>=0)
    assert np.allclose(r['W'].diagonal(),1)


def test_graph_pycolvis_route():
    rng=np.random.default_rng(5)
    X=np.vstack([rng.normal(i,1,size=(20,4)) for i in range(3)])
    y=np.repeat(['a','b','c'],20)
    r=compute_graph_measures(X,y,graph_backend='pycolvis',M=10,random_state=8)
    assert r['config']['k']==5
    assert r['config']['preprocess']=='l2'
    assert np.isfinite(r['AULS'])
    r3=compute_graph_measures(X,y,graph_backend='pycolvis',M=10,k=3,random_state=8)
    assert r3['config']['k']==3


def test_lda_exact_compared_to_manual_1d():
    X=np.array([[0.],[1.],[2.],[3.],[4.],[5.]])
    y=np.array([0,0,0,1,1,1])
    r=compute_lda_measures(X,y,method='direct',max_dim=2)
    # clase: Var=2/3, Sw=4/3; between=(1.5)^2=2.25
    assert np.isclose(r['m_var'],(4/3)/(2*1))
    assert np.isclose(r['m_sep'],2.25/(4/3))


def test_lda_direct_singular_explicit():
    rng=np.random.default_rng(4)
    X=rng.normal(size=(15,25)); y=np.repeat([0,1,2],5)
    with pytest.raises(np.linalg.LinAlgError):
        compute_lda_measures(X,y,method='direct',max_dim=30)
    with pytest.warns(RuntimeWarning):
        res=compute_lda_measures(X,y,method='pycolvis_direct',max_dim=30)
    assert np.isfinite(res['m_sep'])
    assert np.isclose(res['m_var'],0,atol=1e-14)


def test_lda_bootstrap_highdim():
    rng=np.random.default_rng(99)
    X=rng.normal(size=(80,700)); y=np.repeat([0,1],40)
    r=compute_lda_measures(X,y,method='bootstrap_random',B=8,n_vectors=12,random_state=0)
    assert np.isfinite(r['m_sep'])
    assert np.isfinite(r['m_var'])
    assert set(r['m_var_por_clase'])=={'0','1'}
    assert len(r['diagnostico']['bootstrap_msep'])==8
    assert r['m_var']>0  # diferencia respecto al mínimo eigen exacto (cero por rango).


def test_preprocess_l2_and_all_api():
    rng=np.random.default_rng(31)
    X=np.vstack([rng.normal(0,1,(25,4)),rng.normal(2,1,(25,4))]); y=np.repeat([0,1],25)
    assert np.allclose(np.linalg.norm(preprocess_embeddings(X,'l2'),axis=1),1)
    z=compute_all_measures(X,y,graph_kwargs={'M':12},lda_kwargs={'B':5})
    assert {'CSG','AULS','cmsAULS','m_sep','m_var','m_var_por_clase'}<=z.keys()


def test_no_implicit_scale_and_range_claim():
    X=np.array([[-3.],[0.],[3.],[30.],[33.],[36.]])
    y=np.repeat([0,1],3)
    out=compute_lda_measures(X,y,method='direct')
    assert out['m_sep']>1  # no restringida matemáticamente a [0,1]
    assert out['m_var']>0
