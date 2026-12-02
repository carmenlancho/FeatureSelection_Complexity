"""Medidas de complejidad/calidad sobre EMBEDDINGS arbitrarios.

AULS y cmsAULS: Li et al. (2022), con la definición operativa de AULS
observada en pycol-vis y una alternativa geométrica explícitamente diferenciada.
Msep, Mvar y Mvar_i: Cho & Lee (2021).

NO confundir calidad y complejidad: mayor Msep => mayor separabilidad; mayor
CSG/AULS/cmsAULS => más solapamiento según el planteamiento de esos autores.
Las medidas Msep/Mvar NO están matemáticamente limitadas a [0,1].

API principal:
  compute_graph_measures(X, y, ...)
  compute_lda_measures(X, y, method='bootstrap_random'|'direct', ...)
  compute_all_measures(X, y, ...)

Para reproducir el estimador de grafo de pycol-vis: graph_backend='pycolvis'.
Para respetar media aritmética y estabilidad logarítmica: 'paper_stable'.
No hay garantía de validez estadística del estimador kNN en dimensión elevada.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
from sklearn.neighbors import NearestNeighbors


def _validate(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(y) != len(X) or min(X.shape) == 0:
        raise ValueError('X debe tener forma (N,d) y y debe tener forma (N,).')
    if not np.isfinite(X).all():
        raise ValueError('Los embeddings contienen NaN o infinitos.')
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError('Se necesitan >=2 clases.')
    return X, y, classes, counts


def preprocess_embeddings(X, mode='none'):
    """Preparación EXPLÍCITA (ningún cambio de datos por defecto)."""
    X = np.asarray(X, dtype=np.float64)
    if mode == 'none':
        return X
    if mode == 'l2':
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        if (norm == 0).any():
            raise ValueError('No se puede normalizar L2: existe una fila nula.')
        return X / norm
    if mode == 'feature_standard':
        sd = X.std(axis=0)
        return (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.)
    if mode == 'global_standard':
        sd = X.std()
        return (X - X.mean()) / sd if sd > 0 else X-X.mean()
    raise ValueError('preprocess debe ser none, l2, feature_standard o global_standard')


def spectral_measures(eigenvalues, *, auls_definition='pycolvis'):
    """Solo autovalores: comprobar fórmulas independientemente del kNN.

    AULS 'pycolvis' = sum_i (lambda[i+1]-lambda[i])/(K-i), según fuente.
    'trapezoid' = área geométrica discreta bajo la curva, NO equivalente
    a la AULS operativa de pycol-vis; solo para análisis comparativo.
    """
    eig = np.asarray(eigenvalues, dtype=float)
    if eig.ndim != 1 or len(eig) < 2 or not np.all(np.isfinite(eig)):
        raise ValueError('Se requieren >=2 autovalores finitos.')
    eig = np.sort(eig)
    if eig[0] < -1e-8:
        raise ValueError('Espectro no propio de un laplaciano semidefinido positivo.')
    eig = np.maximum(eig, 0.)
    K = len(eig)
    gaps = np.diff(eig)
    factors = K - np.arange(K-1)
    norm_gaps = gaps / factors
    csg = float(np.maximum.accumulate(norm_gaps).sum())
    scaled_gaps = (eig[1:]**2-eig[:-1]**2)/(2*factors)
    cms = float(np.maximum.accumulate(scaled_gaps).sum())
    if auls_definition == 'pycolvis':
        auls = float(norm_gaps.sum())
    elif auls_definition == 'trapezoid':
        auls = float(np.sum((eig[:-1] + eig[1:])/2))
    else:
        raise ValueError('auls_definition: pycolvis | trapezoid')
    return {'CSG': csg, 'AULS': auls, 'cmsAULS': cms,
            'normalized_eigengaps': norm_gaps,
            'scaled_eigengaps': scaled_gaps,
            'cummax_normalized': np.maximum.accumulate(norm_gaps),
            'cummax_scaled': np.maximum.accumulate(scaled_gaps),
            'AULS_definition': auls_definition}


def _stable_bray_curtis_from_logs(logS):
    """1 - BrayCurtis = 2 * sum(min(a,b)) / sum(a+b); logaritmos."""
    K = logS.shape[0]
    W = np.eye(K, dtype=float)
    for i in range(K):
        for j in range(i+1, K):
            logs_a, logs_b = logS[i], logS[j]
            log_n = np.log(2.) + logsumexp(np.minimum(logs_a, logs_b))
            log_d = logsumexp(np.concatenate([logs_a, logs_b]))
            W[i,j] = W[j,i] = float(np.clip(np.exp(log_n-log_d),0,1))
    return W


def _graph_paper_stable(X,y,classes, *, M, k, random_state, reference_mode, eps):
    """Eq. Monte Carlo ARITMÉTICA, en logspace; radio kNN euclídeo.

    Volumen de la convención CSG del usuario: hipercubo (2*r_k)^d.
    Mantiene la distinción M_MC vs N_referencia. En autoclase excluye self.
    """
    rng = np.random.default_rng(random_state)
    K, d = len(classes), X.shape[1]
    pools = [X[y == c] for c in classes]
    queries, own_idx, references = [], [], []
    for c, pool in zip(classes, pools):
        n = len(pool)
        if reference_mode == 'all':
            idx = rng.choice(n, size=M, replace=n<M)
            queries.append(pool[idx]); own_idx.append(idx); references.append(pool)
        elif reference_mode == 'M':
            if M>n:
                raise ValueError(f'Clase {c}: M={M} > {n} en reference_mode="M".')
            idx = rng.choice(n, size=M, replace=False)
            queries.append(pool[idx]); own_idx.append(np.arange(M)); references.append(pool[idx])
        else:
            raise ValueError('reference_mode debe ser all o M')
    logS=np.empty((K,K), dtype=float)
    n_zero_radius=0
    for j,ref in enumerate(references):
        if len(ref) <= k:
            raise ValueError(f'Clase de referencia {classes[j]}: se requieren >k={k} datos para autoclase.')
        nn=NearestNeighbors(n_neighbors=k+1,metric='euclidean').fit(ref)
        for i,q in enumerate(queries):
            if i == j:
                dist, ix = nn.kneighbors(q)
                # Eliminar el self por índice, incluso con empates exactos.
                rs = np.empty(len(q))
                for t in range(len(q)):
                    keep=dist[t, ix[t] != own_idx[i][t]]
                    if keep.size < k:
                        # Si la propia muestra no entró por empates, quitar una distancia cero.
                        keep=dist[t,1:]
                    rs[t]=keep[k-1]
            else:
                # Un vecino extra no modifica el k-ésimo.
                dist = nn.kneighbors(q, n_neighbors=k, return_distance=True)[0]
                rs=dist[:,-1]
            n_zero_radius += int((rs <= eps).sum())
            rs=np.maximum(rs,eps)
            logp=np.log(k)-np.log(len(ref))-d*np.log(2*rs)
            logS[i,j]=logsumexp(logp)-np.log(len(q))
    W=_stable_bray_curtis_from_logs(logS)
    return W, {'logS':logS,'S_relative':np.exp(logS-logS.max()),
               'clipped_radii':n_zero_radius,'S_is_relative':True}


def _graph_pycolvis(X,y,classes, *, M,k,random_state):
    """Reproducción de la ruta fuente de pycol-vis (no necesita instalarlo).

    Normalizar L2 es responsabilidad del llamador; la API principal la aplica.
    Muestra de nuevo para cada par (i,j); no excluye self; reescala logp
    restando max(logp); luego exp(mean(logp_normalizada)), i.e. geométrica.
    """
    rng=np.random.default_rng(random_state)
    K=len(classes); d=X.shape[1]
    pools=[X[y==c] for c in classes]
    S=np.zeros((K,K))
    for i,src in enumerate(pools):
        for j,ref in enumerate(pools):
            q=src[rng.choice(len(src), min(M,len(src)),replace=False)]
            kj=min(k,len(ref))
            nn=NearestNeighbors(n_neighbors=kj).fit(ref)
            radius=nn.kneighbors(q,return_distance=True)[0][:,-1]
            log_vol=d*np.log(2*radius + 1e-12)
            logp=np.log(kj)-np.log(len(ref))-log_vol
            logp-=np.max(logp)
            S[i,j]=float(np.exp(np.mean(logp)))
    W=np.eye(K)
    for i in range(K):
        for j in range(i+1,K):
            den=np.sum(np.abs(S[i]+S[j]))
            val=0. if den == 0 else 1-np.sum(np.abs(S[i]-S[j]))/den
            W[i,j]=W[j,i]=val
    return W, {'S':S,'S_is_relative':True,'clipped_radii':None}


def compute_graph_measures(X,y,*, graph_backend='paper_stable',
                           preprocess=None, M=100,k=None,random_state=0,
                           reference_mode='all',auls_definition='pycolvis',
                           eps=1e-12):
    """Computa CSG, AULS y cmsAULS compartiendo un único grafo.

    graph_backend='paper_stable': media ARITMÉTICA del paper en logspace.
    graph_backend='pycolvis': reproduce las decisiones operativas del código
    fuente; aplica L2 y k=5 por defecto si se omite preprocess/k.
    """
    X,y,classes,counts=_validate(X,y)
    if k is None:
        k=5 if graph_backend=='pycolvis' else 3
    if int(M)!=M or M<1 or int(k)!=k or k<1:
        raise ValueError('M y k deben ser enteros >=1.')
    M,k=int(M),int(k)
    if preprocess is None:
        preprocess='l2' if graph_backend=='pycolvis' else 'none'
    # pycol-vis fija k=5; aquí k puede variarse explícitamente para análisis.
    X=preprocess_embeddings(X,preprocess)
    if graph_backend=='paper_stable':
        W, inter=_graph_paper_stable(X,y,classes,M=M,k=k,random_state=random_state,
                                     reference_mode=reference_mode,eps=eps)
    elif graph_backend=='pycolvis':
        W, inter=_graph_pycolvis(X,y,classes,M=M,k=k,random_state=random_state)
    else:
        raise ValueError('graph_backend: paper_stable | pycolvis')
    W_off=W.copy()
    np.fill_diagonal(W_off,0)
    # Evitar cancelación D_ii-W_ii: directamente grado sin lazos propios.
    L=np.diag(W_off.sum(axis=1))-W_off
    eig=np.linalg.eigvalsh(L)
    eig=np.maximum(eig,0)
    metrics=spectral_measures(eig, auls_definition=auls_definition)
    metrics.update({'classes':classes,'counts':counts,'W':W,'L':L,
                    'eigenvalues':eig,'similarity_details':inter,
                    'config':{'backend':graph_backend,'preprocess':preprocess,
                              'M':M,'k':k,'reference_mode':reference_mode,
                              'random_state':random_state}})
    return metrics


def _scatter_matrices(X,y,classes, *, convention='paper'):
    """Sw=Σ_i(1/mi)Σ(x-mui)(x-mui)^T, Sb=Σ_i(mi/N)(mui-mu)(...)^T.

    Paper Cho Eq (2), y la implementación pycol-vis sobre X normalizado L2.
    Necesita O(d²) memoria, usar solo con d reducido.
    """
    d=X.shape[1]; Sw=np.zeros((d,d)); Sb=np.zeros((d,d))
    global_mu=X.mean(axis=0)
    for cl in classes:
        xi=X[y==cl]
        mu=xi.mean(axis=0)
        C=xi-mu
        Sw += (C.T @ C)/len(xi)
        diff=mu-global_mu
        Sb += (len(xi)/len(X))*np.outer(diff,diff)
    return Sw,Sb


def _lda_direct(X,y,classes, *, singular, max_dim):
    d=X.shape[1]; K=len(classes)
    if d>max_dim:
        raise ValueError(f'd={d} es demasiado grande para matrices d×d; use method="bootstrap_random" o aumente max_dim.')
    Sw,Sb=_scatter_matrices(X,y,classes)
    eig_sw=np.linalg.eigvalsh(Sw)
    mineig=float(eig_sw[0]); mvar=max(0.,mineig)/(K*d)
    perclass={}
    for cl in classes:
        z=X[y==cl]; centered=z-z.mean(axis=0)
        class_sw=centered.T @ centered/len(z)
        perclass[str(cl)]=max(0.,float(np.linalg.eigvalsh(class_sw)[0]))/(K*d)
    # scipy eigh(A,B) exige matriz B definida positiva.
    if mineig <= 1e-10*max(1.,float(eig_sw[-1])):
        if singular=='raise':
            raise np.linalg.LinAlgError('Sw singular: Msep exacto puede ser infinito/no definido. Use bootstrap_random, o singular="pinv" como pycol-vis (surrogado).')
        if singular!='pinv':
            raise ValueError('singular=raise|pinv')
        warnings.warn('Sw singular: el pseudoinverso NO reproduce el supremo del cociente de Rayleigh.',RuntimeWarning)
        val=float(np.max(np.real(np.linalg.eigvals(np.linalg.pinv(Sw) @ Sb))))
    else:
        val=float(eigh(Sb,Sw,eigvals_only=True)[-1])
    return {'m_sep':max(0.,val),'m_var':mvar,'m_var_por_clase':perclass,
            'Sw':Sw,'Sb':Sb,'eigenvalues_Sw':eig_sw,
            'diagnostico':{'Sw_singular':mineig<=1e-10*max(1.,float(eig_sw[-1])),
                           'm_sep_pinv_surrogate':singular=='pinv'}}


def _lda_bootstrap(X,y,classes,*, B, sample_ratio, n_vectors,
                   standardize,random_state,min_per_class_bootstrap):
    """Algoritmo 1 de Cho: bootstrap estratificado, vectores unitarios,
    max criterio Fisher por bootstrap y min varianza por bootstrap.
    Sin construir matrices d×d; usa multiplicaciones X_sub @ W.
    """
    if B<1 or n_vectors<1 or not(0<sample_ratio<=1):
        raise ValueError('B,n_vectors>=1 y 0<sample_ratio<=1.')
    rng=np.random.default_rng(random_state)
    N,d=X.shape; K=len(classes)
    pools=[np.flatnonzero(y==c) for c in classes]
    vals_sep=np.empty(B); vals_var=np.empty(B)
    by_class=np.zeros((B,K))
    invalid=0
    for b in range(B):
        ids=[]; cls_ids=[]
        for j,pool in enumerate(pools):
            n_draw=max(min_per_class_bootstrap,int(round(sample_ratio*len(pool))))
            ids.append(rng.choice(pool,size=n_draw,replace=True))
            cls_ids.extend([j]*n_draw)
        ids=np.concatenate(ids)
        Y=X[ids]
        lab=np.array(cls_ids)
        if standardize=='global':
            mu=Y.mean(); sd=Y.std()
            Y=(Y-mu)/sd if sd>0 else Y-mu
        elif standardize=='feature':
            mu=Y.mean(axis=0);sd=Y.std(axis=0)
            Y=(Y-mu)/np.where(sd>0,sd,1.)
        elif standardize!='none':
            raise ValueError('standardize: global|feature|none')
        directions=rng.standard_normal(size=(d,n_vectors))
        lengths=np.linalg.norm(directions,axis=0)
        directions/=np.maximum(lengths,np.finfo(float).tiny)
        projection=Y@directions  # (N_boot, n_vectors), memoria pequeña
        global_mean=projection.mean(axis=0)
        sw=np.zeros(n_vectors);sb=np.zeros(n_vectors)
        sw_classes=np.zeros((K,n_vectors))
        for j in range(K):
            p=projection[lab==j]
            cm=p.mean(axis=0)
            variance=((p-cm)**2).mean(axis=0)  # 1/n_i, como Cho
            sw_classes[j]=variance
            sw+=variance
            sb+=len(p)/len(projection)*(cm-global_mean)**2
        ratios=np.full(n_vectors, np.nan)
        ok=sw>np.finfo(float).tiny
        ratios[ok]=sb[ok]/sw[ok]
        # Variabilidad cero con separación no nula => ratio infinito.
        ratios[(~ok)&(sb>0)]=np.inf
        if np.isnan(ratios).all():
            invalid+=1; vals_sep[b]=np.nan
        else:
            vals_sep[b]=np.nanmax(ratios)
        vals_var[b]=float(sw.min())/(K*d)
        by_class[b,:]=sw_classes.min(axis=1)/(K*d)
    return {'m_sep':float(np.nanmean(vals_sep)) if invalid<B else float('nan'),
            'm_var':float(vals_var.mean()),
            'm_var_por_clase':{str(c):float(by_class[:,j].mean()) for j,c in enumerate(classes)},
            'diagnostico':{'bootstrap_invalidos_msep':invalid,
                           'bootstrap_msep':vals_sep,'bootstrap_mvar':vals_var,
                           'bootstrap_mvar_por_clase':by_class}}


def compute_lda_measures(X,y,*,method='bootstrap_random',
                         preprocess=None, B=100, sample_ratio=0.25,
                         n_vectors=10,standardize='global',random_state=0,
                         min_per_class_bootstrap=2, singular='raise',max_dim=400):
    """Msep, Mvar y Mvar_i de Cho. Msep ↑=más separabilidad (no complejidad).

    method='bootstrap_random': algoritmo de Cho (aproximación), apto para d alto.
    method='direct': matrices de covarianzas d×d, espectro exacto si Sw no singular.
    preprocess=None -> 'none' para bootstrap, 'l2' para direct_pycolvis.
    method='pycolvis_direct': normaliza L2 + pseudoinverso para Sw singular.
    """
    X,y,classes,counts=_validate(X,y)
    if preprocess is None:
        preprocess='l2' if method=='pycolvis_direct' else 'none'
    X=preprocess_embeddings(X,preprocess)
    if min_per_class_bootstrap < 2 or int(min_per_class_bootstrap)!=min_per_class_bootstrap:
        raise ValueError('min_per_class_bootstrap debe ser un entero >=2.')
    if method=='bootstrap_random':
        result=_lda_bootstrap(X,y,classes,B=B,sample_ratio=sample_ratio,
                              n_vectors=n_vectors,standardize=standardize,
                              random_state=random_state,min_per_class_bootstrap=int(min_per_class_bootstrap))
    elif method in ('direct','pycolvis_direct'):
        result=_lda_direct(X,y,classes,singular='pinv' if method=='pycolvis_direct' else singular,
                           max_dim=max_dim)
    else:
        raise ValueError('method: bootstrap_random | direct | pycolvis_direct')
    result['config']={'method':method,'preprocess':preprocess,
                      'B':B if method=='bootstrap_random' else None,
                      'sample_ratio':sample_ratio if method=='bootstrap_random' else None,
                      'n_vectors':n_vectors if method=='bootstrap_random' else None,
                      'min_per_class_bootstrap':min_per_class_bootstrap if method=='bootstrap_random' else None,
                      'standardize':standardize if method=='bootstrap_random' else None,
                      'random_state':random_state}
    result['classes']=classes
    return result


def compute_all_measures(X,y,*, graph_kwargs=None,lda_kwargs=None):
    """Ejecuta las cuatro medidas de una vez; también devuelve CSG y Mvar_i.
    El cálculo espectral de AULS/cmsAULS/CSG se comparte.
    """
    graph=compute_graph_measures(X,y,**(graph_kwargs or {}))
    lda=compute_lda_measures(X,y,**(lda_kwargs or {}))
    return {'CSG':graph['CSG'],'AULS':graph['AULS'],
            'cmsAULS':graph['cmsAULS'],'m_sep':lda['m_sep'],
            'm_var':lda['m_var'],'m_var_por_clase':lda['m_var_por_clase'],
            'graph_details':graph,'lda_details':lda}


if __name__=='__main__':
    rng=np.random.default_rng(42)
    X=np.vstack([rng.normal(i*1.0,1.,size=(60,5)) for i in range(3)])
    y=np.repeat([0,1,2],60)
    result=compute_all_measures(X,y,graph_kwargs={'M':25,'k':3},
                                lda_kwargs={'B':20,'n_vectors':10})
    for name in ('CSG','AULS','cmsAULS','m_sep','m_var'):
        print(name, '=',result[name])
