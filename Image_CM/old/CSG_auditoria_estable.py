"""CSG numéricamente estable para auditar la implementación original.

Diseñado como material de investigación: recibe cualquier embedding X (N,d) y etiquetas y.
No presupone que la representación sea de imágenes, CNN, PCA ni otra transformación.

ADVERTENCIA METODOLÓGICA: resolver el overflow NO resuelve la maldición de la
 dimensionalidad del estimador de densidad k-NN. Contrastarlo con pruebas de
 sensibilidad y rendimiento predictivo externo.
"""

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp
from sklearn.neighbors import NearestNeighbors


def _log_knn_density(queries, references, k, metric, volume, eps=1e-12,
                     own_indices=None):
    """log(k/(N_ref*V)); own_indices especifica el índice real en references.

    Para muestras repetidas con idénticas coordenadas, las búsquedas k-NN
    pueden empatar; se retira un vecino de distancia cero para autocomparación.
    """
    queries = np.asarray(queries, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)
    n, d = references.shape
    if volume == 'chebyshev_cube' and metric != 'chebyshev':
        raise ValueError('chebyshev_cube requiere metric="chebyshev".')
    if volume in ('euclidean_cube', 'euclidean_ball') and metric != 'euclidean':
        raise ValueError(f'{volume} requiere metric="euclidean".')
    n_neighbors = k + (own_indices is not None)
    if n < n_neighbors:
        raise ValueError(f'La clase de referencia requiere >= {n_neighbors} puntos; tiene {n}.')
    model = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    model.fit(references)
    distances, indices = model.kneighbors(queries)
    if own_indices is not None:
        # Intentar quitar la observación exacta, no solamente el vecino más próximo.
        own_indices = np.asarray(own_indices)
        keep = indices != own_indices[:, None]
        rk = np.empty(len(queries), dtype=float)
        for a in range(len(queries)):
            vals = distances[a, keep[a]]
            if len(vals) >= k:
                rk[a] = vals[k - 1]
            else:
                # Un empate exacto puede ocultar la propia muestra en k+1 vecinos.
                # Sustituto: retiramos uno de distancia 0 (idéntico a la muestra).
                if not np.isclose(distances[a, 0], 0, atol=eps):
                    raise ValueError('No se puede identificar el auto-vecino.')
                rk[a] = distances[a, 1:][k - 1]
    else:
        rk = distances[:, k-1]
    n_clipped = int((rk <= eps).sum())
    rk = np.maximum(rk, eps)
    if volume == 'euclidean_ball':
        log_unit_ball = (d/2)*np.log(np.pi) - gammaln(d/2 + 1)
        logv = log_unit_ball + d * np.log(rk)
    else:
        logv = d * np.log(2 * rk)
    logp = np.log(k) - np.log(n) - logv
    if not np.all(np.isfinite(logp)):
        raise FloatingPointError('Log-densidades no finitas: revise X, escala, NaN/Inf.')
    return logp, n_clipped


def compute_W_from_logS(logS, signature_axis='row'):
    """Bray-Curtis desde log(S) SIN exponenciar S.

    1 - (sum |a-b|)/(sum(a+b)) == 2*sum(min(a,b))/sum(a+b), a,b>=0.
    La identidad hace posible calcular log-numerador y log-denominador.
    signature_axis='row' es la ecuación (5) y ambas implementaciones.
    signature_axis='column' permite investigar la frase ambigua del paper.
    """
    logS = np.asarray(logS, dtype=float)
    if logS.ndim != 2 or logS.shape[0] != logS.shape[1]:
        raise ValueError('Se necesita una matriz logS cuadrada.')
    signatures = logS if signature_axis == 'row' else logS.T
    if signature_axis not in ('row', 'column'):
        raise ValueError('signature_axis debe ser row o column.')
    K = len(signatures)
    W = np.eye(K)
    for i in range(K):
        for j in range(i+1, K):
            a, b = signatures[i], signatures[j]
            log_top = np.log(2) + logsumexp(np.minimum(a, b))
            log_bottom = logsumexp(np.r_[a, b])
            W[i, j] = W[j, i] = float(np.clip(np.exp(log_top - log_bottom), 0, 1))
    return W


def compute_csg_estable(X, y, M=100, k=3, random_state=0,
                        reference_mode='all', volume='euclidean_cube',
                        signature_axis='row', eps=1e-12):
    """CSG robusto con salida de intermedios.

    reference_mode='all': mismo conjunto de referencia N_j que el código del usuario.
    reference_mode='M': referencia de M puntos/clase (lectura literal del paper).
    volume: 'euclidean_cube' replica la convención del usuario;
            'euclidean_ball' es volumen de una bola euclídea;
            'chebyshev_cube' usa vecino L-infinito y cubo asociado.

    No normaliza las filas de embeddings. Mantiene el k y M especificados.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(y) != len(X):
        raise ValueError('X debe ser (N,d), y debe ser (N,).')
    if not np.isfinite(X).all():
        raise ValueError('X contiene NaN o Inf.')
    if M < 1 or k < 1:
        raise ValueError('M y k deben ser positivos.')
    if reference_mode not in ('all', 'M'):
        raise ValueError('reference_mode debe ser all o M.')
    classes = np.unique(y)
    K = len(classes)
    if K < 2:
        raise ValueError('Se necesitan al menos dos clases.')
    rng = np.random.default_rng(random_state)
    indices_by_class = {cl: np.flatnonzero(y == cl) for cl in classes}
    selected = {}
    refs = {}
    own_mappings = {}
    for cl in classes:
        ix = indices_by_class[cl]
        if reference_mode == 'all':
            local = rng.choice(len(ix), size=M, replace=(len(ix) < M))
            selected[cl] = X[ix[local]]
            refs[cl] = X[ix]
            own_mappings[cl] = local
        else:
            if len(ix) < M:
                raise ValueError(f'Clase {cl}: no puede seleccionar M={M} referencias sin reemplazo.')
            local = rng.choice(len(ix), size=M, replace=False)
            selected[cl] = X[ix[local]]
            refs[cl] = selected[cl]
            own_mappings[cl] = np.arange(M)
    metric = 'chebyshev' if volume == 'chebyshev_cube' else 'euclidean'
    logS = np.empty((K, K), dtype=float)
    n_clip_total = 0
    for i, ci in enumerate(classes):
        for j, cj in enumerate(classes):
            logp, n_clip = _log_knn_density(
                selected[ci], refs[cj], k=k, metric=metric,
                volume=volume, eps=eps,
                own_indices=own_mappings[ci] if i == j else None)
            n_clip_total += n_clip
            logS[i, j] = logsumexp(logp) - np.log(len(logp))
    W = compute_W_from_logS(logS, signature_axis=signature_axis)
    L = np.diag(W.sum(axis=1)) - W
    eig = np.maximum(np.linalg.eigvalsh(L), 0)
    gaps = np.diff(eig)
    norm_gaps = gaps / (K - np.arange(K-1))
    cumulative_max = np.maximum.accumulate(norm_gaps)
    details = pd.DataFrame({'i': np.arange(K-1),
                            'eigengap': gaps, 'normalized_eigengap': norm_gaps,
                            'cummax': cumulative_max})
    logmax = np.max(logS)
    # S_scaled tiene un máximo 1. NO es S absoluta; sirve para visualizar.
    S_scaled = np.exp(logS - logmax)
    return {
        'CSG': float(cumulative_max.sum()),
        'log_S': pd.DataFrame(logS, index=classes, columns=classes),
        'S_scaled': pd.DataFrame(S_scaled, index=classes, columns=classes),
        'W': pd.DataFrame(W, index=classes, columns=classes),
        'L': pd.DataFrame(L, index=classes, columns=classes),
        'eigenvalues': eig, 'spectral_details': details,
        'n_distances_clipped': n_clip_total,
        'config': {'M': M, 'k': k, 'reference_mode': reference_mode,
                   'volume': volume, 'signature_axis': signature_axis,
                   'normalized_embedding': False}
    }


def diagnostico_resultado_original(resultado):
    """Diagnóstico inmediato del pipeline original (sin recomputar vecinos)."""
    S = np.asarray(resultado['S'], dtype=float)
    W = np.asarray(resultado['W'], dtype=float)
    return {
        'shape_S': S.shape,
        'zeros_S': int((S == 0).sum()),
        'total_S': int(S.size),
        'frac_zeros_S': float((S == 0).mean()),
        'nonfinite_S': int((~np.isfinite(S)).sum()),
        'all_zero_S': bool(np.all(S == 0)),
        'W_off_diagonal': W[np.triu_indices_from(W, k=1)],
        'eigenvalues': resultado['eigenvalues'],
        'CSG': resultado['CSG']
    }
