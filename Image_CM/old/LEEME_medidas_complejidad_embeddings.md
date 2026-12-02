# AULS, cmsAULS, m-sep y m-var sobre cualquier embedding

## Archivos

- `Estudio_AULS_cmsAULS_msep_mvar_embeddings.ipynb`: 44 celdas explicativas y ejecutadas. Introducción conceptual, derivación de ecuaciones, implementación manual del cálculo de S/W/L, comparaciones metodológicas, pruebas sintéticas, LDA directo y bootstrap.
- `medidas_complejidad_embeddings.py`: módulo de investigación independiente de los modelos de extracción de características.
- `test_medidas_complejidad_embeddings.py`: pruebas automatizadas (9 tests, pasados).

## Requisitos

Python 3.10+; `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `jupyter` o `ipykernel`, `nbformat`, `nbclient` para volver a ejecutar el notebook, `pytest` para los tests.

```
pip install numpy scipy scikit-learn pandas matplotlib jupyter pytest
pytest -q test_medidas_complejidad_embeddings.py
```

Los tres archivos deben estar en el **mismo directorio**, o el módulo debe estar incluido en `PYTHONPATH`.

## Ejemplo de API

```python
from medidas_complejidad_embeddings import compute_all_measures

# X_emb: numpy array (N, d); y: vector de etiquetas (N,)
resultado = compute_all_measures(
    X_emb, y,
    graph_kwargs=dict(graph_backend='paper_stable', M=100, k=3,
                      reference_mode='all', random_state=0,
                      auls_definition='pycolvis'),
    lda_kwargs=dict(method='bootstrap_random', B=100,
                    sample_ratio=.25, n_vectors=10,
                    min_per_class_bootstrap=2,
                    standardize='global', random_state=0),
)
print({n: resultado[n] for n in ('AULS', 'cmsAULS', 'm_sep', 'm_var')})
print(resultado['m_var_por_clase'])
```

`compute_all_measures` devuelve también CSG y diagnósticos: `resultado['graph_details']` incluye W, L, espectro y detalles de S; `resultado['lda_details']` guarda detalles del bootstrap o las matrices directas.

## Opciones de implementación

**Grafo**
- `graph_backend='paper_stable'`: media ARITMÉTICA Monte Carlo conforme a la ecuación del paper, con cálculo estable en escala logarítmica. Por defecto **no** normaliza embeddings, `k=3`. Excluye el autovecino explícitamente. `reference_mode='all'` utiliza todas las observaciones de la clase de referencia, `reference_mode='M'` utiliza M referencias.
- `graph_backend='pycolvis'`: reproduce el estimador geométrico relativo del código público de `pycol-vis`; por defecto normaliza L2 por fila y usa `k=5`. No requiere el paquete original instalado. El muestreo utiliza `numpy.random.Generator` local, por tanto **no garantiza coincidencia exacta con la misma semilla** del paquete original.
- `auls_definition='pycolvis'`: AULS = suma de eigengaps normalizados, como su implementación. `auls_definition='trapezoid'` calcula un **área geométrica discreta exploratoria** y no debe atribuirse como fórmula explícita del paper de Li.

**LDA**
- `method='bootstrap_random'`: Cho y Lee, con bootstrap estratificado y proyecciones aleatorias. No construye matrices d×d; parámetros `B`, `sample_ratio`, `n_vectors`, `standardize` (`global`, `feature`, `none`), `min_per_class_bootstrap` y `random_state`.
- `method='direct'`: descomposición exacta de matrices de dispersión d×d cuando `Sw` es definida positiva; **lanza error** si es singular (para no ocultar que el supremo del cociente puede divergir).
- `method='pycolvis_direct'`: normaliza L2 por fila y usa, para `Sw` singular, pseudoinversa como `pycol-vis`. Es un **surrogado** y debe etiquetarse como tal. Para evitar gastar RAM accidentalmente, `max_dim=400` bloquea por defecto matrices d×d mayores.

**Rangos y sentido**
- CSG, AULS, cmsAULS: no negativos; mayor valor implica mayor solapamiento espectral, dentro de las hipótesis del método.
- m-sep: mayor valor corresponde a **mayor separabilidad**, no dificultad; matemáticamente no está acotado por 1.
- m-var: varianza mínima intraclase; no está acotada por 1; en dimensión > N-K el valor exacto puede ser 0 por **rango**, y el estimador por proyecciones puede ser positivo. Valor alto/bajo no debe interpretarse automáticamente como dificultad.
- `Mvar_i` proporciona además el valor por clase.

## Diferencias no resueltas y advertencias

1. El paper de Li no fija en la ecuación de cmsAULS una fórmula autónoma inequívoca de AULS; se ha optado por la definición del código público de `pycol-vis` para reproducirla.
2. CSG, AULS y cmsAULS **comparten el mismo grafo**; errores de estimación de S contaminarán a las tres.
3. Para **dos clases**, con Laplaciano no normalizado, CSG = AULS_pycolvis = `w` y cmsAULS = `w²`, donde `w` es el único peso interclase. No son fuentes independientes de información en ese caso.
4. El código de los autores de Cho usa mínimo 30 muestras por clase en algunos experimentos; nuestra API usa 2 por defecto y deja cambiarlo. Ambos métodos requieren explicar esta decisión al comparar números.
5. El bootstrap no es necesariamente un estimador insesgado del verdadero autovalor mínimo/máximo. Su precisión depende de `B`, número de direcciones y muestreo.
6. Haber evitado overflow **no** resuelve la maldición de dimensionalidad de la estimación k-NN. Estudiar dimensión, escalado, perturbaciones de etiquetas y varias semillas.
7. La ruta `pycolvis` reproduce decisiones de las funciones públicas consultadas el 27/10/2026; no constituye una certificación de igualdad bit a bit con una versión concreta instalada de la librería.

## Fuentes

- Li et al. (2022), *Dataset complexity assessment based on cumulative maximum scaled area under Laplacian spectrum*, sección 3.4, ecuaciones (8)-(9).
- Cho y Lee (2021), *Data Quality Measures and Efficient Evaluation Algorithms for Large-Scale High-Dimensional Data*, secciones 3.2-3.3, algoritmo 1.
- Branchaud-Charron et al. (2019), *Spectral Metric for Dataset Complexity Assessment*, origen de CSG.
- `https://github.com/DiogoApostolo/pycol-vis/blob/main/src/pycol_vis/overlap/overlap_utils.py`
- `https://github.com/DiogoApostolo/pycol-vis/blob/main/src/pycol_vis/overlap/overlap_measures.py`
- `https://github.com/Hyeongmin-Cho/Efficient-Data-Quality-Measures-for-High-Dimensional-Classification-Data`
