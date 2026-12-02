"""Adaptador para aplicar m-sep y m-var OFICIALES de pycol-vis a embeddings externos.

Importante: NO implementa de nuevo m-sep ni m-var. Invoca las funciones
originales de pycol-vis y su función original de reducción dimensional.

Fuentes del proyecto (consultadas el 18-11-2026):
  pycol_vis/overlap/overlap_measures.py
  pycol_vis/embeddings/reduction_utils.py
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from pycol_vis.overlap.overlap_measures import m_sep_measure, m_var_measure
from pycol_vis.embeddings.reduction_utils import dim_reduction


def evaluar_pycolvis(
    embeddings: np.ndarray,
    etiquetas: np.ndarray,
    *,
    reduccion: str | None = None,
    n_componentes: int = 10,
    nombre: str = "embedding",
    limite_matrices_gib: float | None = 0.5,
) -> dict[str, Any]:
    """Evalúa con funciones OFICIALES m-sep y m-var sobre cualquier X, y.

    reduccion: None, 'pca' o 'tsne'.
    n_componentes: 10 replica el default de PCA del ImageComplexity.
                   Para t-SNE con la implementación de la librería usar 2 o 3.
    limite_matrices_gib: umbral preventivo para la memoria ocupada SOLO por
                          las dos matrices densas d×d en float64; el consumo
                          real puede ser notablemente mayor. None desactiva.
    """
    X = np.asarray(embeddings)
    y = np.asarray(etiquetas).reshape(-1)
    if X.ndim != 2:
        raise ValueError("embeddings debe tener forma (N, d).")
    if not np.issubdtype(X.dtype, np.number) or not np.isrealobj(X):
        raise ValueError("Los embeddings deben ser numéricos reales.")
    if not np.all(np.isfinite(X)):
        raise ValueError("Los embeddings contienen NaN o infinito.")
    if X.shape[0] != y.shape[0]:
        raise ValueError("Cada embedding debe tener exactamente una etiqueta.")
    if X.shape[0] < 10 or X.shape[1] < 2 or np.unique(y).size < 2:
        raise ValueError("pycol-vis exige N>=10, d>=2 y al menos dos clases.")
    if reduccion not in (None, "pca", "tsne"):
        raise ValueError("reduccion debe ser None, 'pca' o 'tsne'.")
    if reduccion is not None and (not isinstance(n_componentes, int) or n_componentes < 2):
        raise ValueError("n_componentes debe ser un entero >= 2.")
    if reduccion == "pca" and n_componentes > min(X.shape):
        raise ValueError("PCA requiere n_componentes <= min(N, d).")
    if reduccion == "tsne":
        if n_componentes > 3:
            raise ValueError(
                "El TSNE oficial usa Barnes-Hut por defecto: n_componentes debe "
                "ser 2 o 3. Usa n_componentes=2 para esta comparación."
            )
        if X.shape[0] <= 30:
            raise ValueError("El TSNE oficial usa perplexity=30: se necesita N>30.")

    inicio = perf_counter()
    # Invoca la reducción OFICIAL de pycol-vis: PCA() o TSNE(random_state=42).
    X_metrica = X if reduccion is None else dim_reduction(
        embs=X, method=reduccion, n_components=n_componentes
    )

    # La normalización L2 por observación la hacen internamente m_sep_measure
    # y m_var_measure, igual que en el paquete original. No se duplica aquí.
    if np.any(np.linalg.norm(X_metrica, axis=1) == 0):
        raise ValueError(
            "Hay embeddings de norma cero después del paso de reducción. "
            "pycol-vis dividiría por cero durante su normalización L2."
        )

    d_final = X_metrica.shape[1]
    matrices_gib = 2 * (d_final ** 2) * 8 / (1024 ** 3)
    if limite_matrices_gib is not None and matrices_gib > limite_matrices_gib:
        raise MemoryError(
            f"pycol-vis construiría al menos dos matrices {d_final}x{d_final}: "
            f"~{matrices_gib:.2f} GiB solo para esas matrices; eigensolvers "
            "y temporales requieren más. Activa PCA/t-SNE o ajusta "
            "conscientemente el límite."
        )

    # ESTAS SON LAS FUNCIONES REALES DE PYCOL-VIS: ninguna fórmula reimplementada.
    m_sep = float(m_sep_measure(X_metrica, y))
    m_var = float(m_var_measure(X_metrica, y))

    return {
        "embedding": nombre,
        "reduccion": "ninguna" if reduccion is None else reduccion,
        "n_componentes": d_final,
        "N": X.shape[0],
        "d_original": X.shape[1],
        "d_utilizada": d_final,
        "m_sep": m_sep,
        "m_var": m_var,
        "segundos": perf_counter() - inicio,
        "origen_calculo": "pycol-vis oficial",
    }


def comparar_embeddings(
    conjuntos: dict[str, tuple[np.ndarray, np.ndarray]],
    configuraciones: list[tuple[str | None, int]] | None = None,
    *,
    limite_matrices_gib: float | None = 0.5,
) -> pd.DataFrame:
    """Tabla de comparaciones entre embeddings y reducciones.

    Cada entrada de conjuntos tiene la forma nombre: (X, y), por lo que
    se pueden comparar embeddings con etiquetas y muestras independientes.
    Las incidencias se registran explícitamente como error, sin falsificar puntuaciones.
    """
    if configuraciones is None:
        configuraciones = [(None, 10), ("pca", 10), ("tsne", 2)]
    filas = []
    for nombre, (X, y) in conjuntos.items():
        for reduccion, n_componentes in configuraciones:
            try:
                fila = evaluar_pycolvis(
                    X, y, reduccion=reduccion, n_componentes=n_componentes,
                    nombre=nombre, limite_matrices_gib=limite_matrices_gib,
                )
                fila["error"] = ""
            except Exception as exc:
                Xa = np.asarray(X)
                fila = {
                    "embedding": nombre,
                    "reduccion": "ninguna" if reduccion is None else reduccion,
                    "n_componentes": n_componentes if reduccion else Xa.shape[1],
                    "N": Xa.shape[0],
                    "d_original": Xa.shape[1],
                    "d_utilizada": np.nan,
                    "m_sep": np.nan,
                    "m_var": np.nan,
                    "segundos": np.nan,
                    "origen_calculo": "pycol-vis oficial",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            filas.append(fila)
    return pd.DataFrame(filas)
