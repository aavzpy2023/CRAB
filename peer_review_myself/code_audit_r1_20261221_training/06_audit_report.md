# Auditoría del código de entrenamiento — CRAB

**Proyecto:** CRAB (RNAmining) — **Commit:** `179780f` (limpio; solo la carpeta de auditoría sin seguir)
**Artículo:** no hay manuscrito en el repositorio. Las afirmaciones contra las que se audita son
`backend/app/training/README.md`, `context.md`, los docstrings y lo que los runs guardan.
**Fecha:** 2026-12-21
**Alcance:** `backend/app/training/` (1.148 líneas: `cli.py`, `dataset.py`, `pipeline.py`, `tuning.py`,
`models.py`, `evaluation.py`, `estimate.py`, los dos lanzadores) y los dos runs publicados
`runs/balanced_20261221_1613` y `runs/full_20261221_1613`.
**No auditado, del que se depende:** `app/utils/feature_extraction.extract_3mers` (sí se comprobó su
contrato: 64 frecuencias de codones no solapados que suman 1), `app/utils/validators.clean_sequence`,
`app/utils/model_loader.write_metadata`. Quedan fuera la API, el frontend y `standalone.zip`.

## Veredicto

| Pregunta | Veredicto | Base |
|---|---|---|
| Validez (fuga, particiones, anidamiento, métricas) | **sólida, con un punto de diseño que declarar** | 8 sondas comprobadas, 14 pruebas ejecutables en verde, 1 hallazgo mayor |
| Fidelidad (el código hace lo que dice la documentación) | **coincide** | 10 pasos: 10 `match`, 0 `differs`, 0 `paper-only`, 0 `pipeline-only` |
| Números (las cifras principales recomputan) | **8 PASS / 0 FAIL** | cortes y métricas recomputados con implementación independiente |
| Rerunnabilidad | **parcial** | determinismo verificado en datos sintéticos; los runs reales no se relanzaron (días de CPU) |

## Matriz de pasos (documentación ↔ código)

| Paso documentado | Paso del código | Estado | Evidencia |
|---|---|---|---|
| «Features: 64 frecuencias de codones, las mismas que la API» | `dataset.build_table` → `extract_3mers` | match | suma = 1.0; codones no solapados comprobados |
| «Secuencias con caracteres fuera de ACGTUN se cuentan, no abortan» | `dataset.iter_clean_records` | match | `parse_stats` del run completo: 7 excluidas (K5 W2 R2 S1 Y1), 0 ncRNA |
| «Partición 80/20 agrupada por especie» | `dataset.train_test_indices` (`StratifiedGroupKFold`, primer pliegue) | match | prueba de disjunción por grupo en verde; `grouped_split: true` en ambos runs |
| «Rejillas: XGBoost 72, RF 36, SVM 12» | `models.get_model_specs` | match | 3·3·2·2·2=72, 2·3·3·2=36, 4·3=12 |
| «La rejilla completa siempre se busca» | `tuning._search` (`GridSearchCV` salvo `--n-iter`) | match | `n_iter: null` en ambos runs |
| «Se amplía una vez si el mejor toca un borde Y el F1 CV < min-f1» | `tuning.tune:129` | match | `grid_extended: false` en ambos (CV F1 ≥ 0,95) |
| «Corte = F1-máximo sobre predicciones fuera de pliegue del train» | `tuning.oof_thresholds` | match | recomputado por fuerza bruta: PASS |
| «Youden se reporta al lado» | `tuning.cutoffs_from_scores` | match | recomputado: PASS |
| «Reajuste final sobre todo el train» | `tuning.fit_best` | match | lectura del flujo de datos |
| «Una sola pasada sobre el test» | `pipeline.compare_models:84-86` | match | espía de `fit`: ninguna fila de test llega a un ajuste |

## Hallazgos que afectan a lo que el artículo puede afirmar

### C1. La elección del modelo usa datos que luego son test del run completo — ADDRESSABLE

**Dónde:** `run_experiment.sh:76-78` (el síntoma), el diseño de los dos experimentos (la causa)
**Sonda:** anidamiento de la selección de modelo

El algoritmo ganador se decide en el run balanceado y se fija para el completo. Pero los 30.196 ncRNA
del balanceado son **todo** `ncRNA.fasta` (mismo sha256 `5b17ea81…` en los dos runs) y sus 30.196 CDS
son una submuestra de `cRNA_full.fasta` (`provenance.subsample.source_sha256 fec8836f…`). El run
completo vuelve a partir por su cuenta, así que unos 6.041 ncRNA que intervinieron en la elección
caen en su conjunto de test (`test_class_counts {'0': 850884, '1': 6041}`).

**Qué significa y qué no.** La decisión en sí es robusta: XGBoost ganó por 0,007 de F1 al SVM, y el
SVM ni siquiera escala a 4,28 M de filas, así que es el algoritmo correcto bajo cualquier criterio.
Lo que arrastra el sesgo es **la cifra del run completo** (F1 0,9614), optimista por haber elegido el
mejor de tres sobre datos que la solapan. El tamaño es **estimado, no medido**: los tres candidatos
están dentro de 0,009 de F1 entre sí en el balanceado, así que la inflación es de ese orden como cota.
**El experimento balanceado por sí solo no está afectado y su ranking se sostiene.**

**Qué hacer.** Es cuestión de redacción, no de volver a calcular: declarar en Métodos que el algoritmo
se seleccionó en el experimento balanceado y que el run completo **caracteriza** ese algoritmo en vez
de seleccionarlo. Derivar `--models` del `results.csv` del balanceado hace explícita la dependencia,
pero **no la elimina**. Eliminarla exigiría seleccionar dentro del train del run completo, lo que
cuesta otra búsqueda de hiperparámetros sobre 3,4 M de filas y no cambiaría al ganador.

## Otros hallazgos

| # | Severidad | Lente | Ubicación | Hallazgo | Acción |
|---|---|---|---|---|---|
| 1 | menor | validez | `dataset.py:148` | El agrupado es todo-o-nada: una cabecera sin especie pone `groups=None` y el run entero pierde la partición por especie. Está avisado por consola y **no se disparó** en ninguno de los dos runs | Lanzar error o descartar esas filas, en vez de desactivar el agrupado |
| 2 | menor | fidelidad | `evaluation.py:56` y `dataset.py:285` | Dos columnas `eligible` con el mismo nombre y distinto denominador: test (315 / 378 especies) frente a dataset completo (1.709 / 1.901) | Renombrar una y decir en el pie qué partición es |
| 3 | menor | fidelidad | `tuning.py:129-133` | Tras ampliar la rejilla, `grid_edges` sigue describiendo la rejilla original | Recalcular los bordes sobre la rejilla ampliada |
| 4 | menor | fidelidad | `cli.py:103` | `k` sale del recuento crudo de ncRNA, antes de la limpieza: con rechazos la proporción se desvía de la pedida | Contar `k` sobre las secuencias conservadas |
| 5 | menor | higiene | `pyproject.toml:10-19` | Dependencias solo con cota inferior; los runs usaron sklearn 1.9.1 / xgboost 3.2.0 (sí registrado en `run_config.versions`) | Publicar un lock junto al registro de Zenodo |
| 6 | info | validez | `pipeline.py:72-73` | `pos_weight` se calcula una vez sobre todo el train y se usa dentro de cada pliegue | Ninguna. Es constante a priori, no ajustada |
| 7 | info | higiene | `pipeline.py:140` | No se guardan las puntuaciones del test (sí las OOF) | Opcional; las cifras se recomputaron igual por la vía de especies |

## Comprobado y correcto

- **Sin fuga de preprocesado.** El `StandardScaler` del SVM va dentro de un `Pipeline` de sklearn, así
  que se ajusta por pliegue (`models.py:72`). El inventario estático marcó 0 banderas en 29 llamadas.
- **Ninguna fila de test llega a un ajuste durante el tuning.** Espía sobre `XGBClassifier.fit`: la
  unión de índices vistos no intersecta el test.
- **Partición y pliegues disjuntos por especie.** Verificado en la partición externa y en los 5
  pliegues internos.
- **El corte es óptimo de verdad, a cualquier prevalencia.** Recomputado por fuerza bruta sobre todas
  las puntuaciones distintas de los `oof/*.npz`: el F1 del corte reportado iguala el máximo alcanzable
  en los 4 pares modelo/run, hasta 15 decimales. **El bug de los cuantiles está cerrado**, y hay prueba
  de regresión a prevalencias 50 %, 5 % y 0,5 %.
- **`score > corte` equivale exactamente a `score >= umbral de la curva`.** El `nextafter` de
  `_plateau_cutoff` hace lo que dice.
- **Youden está bien calculado**, también en el run completo: su 0,000447 es el óptimo real de
  sensibilidad+especificidad−1 (valor 0,982). No es un fallo, es que el criterio no sirve a 141:1.
- **Las cifras principales recomputan exactas.** Precisión, recall, F1 y exactitud de los 4 pares
  modelo/run reconstruidas desde `per_species_*.csv` por una vía independiente: desviación ≤ 1,1e-16.
- **Muestreo por reservorio correcto y uniforme.** Misma semilla → misma muestra; semillas distintas →
  muestras distintas; sobre 400 semillas la desviación típica de las frecuencias de selección queda
  muy por debajo de la cota; `k ≥ registros` devuelve el archivo entero.
- **Determinismo.** Dos ejecuciones de `compare_models` con la misma semilla dan `results` idénticos.
- **`pos_weight` sale solo del train**, no del conjunto completo.
- **Sin duplicados en los datos balanceados reales:** 0 vectores de características repetidos y 0
  `seq_id` repetidos en las 60.392 filas de `table.csv`. No se pudo comprobar `cRNA_full.fasta`, que
  está solo en el PC del trabajo.
- **Estratificación efectiva:** los 5 pliegues del run completo llevan entre 4.827 y 4.837 ncRNA.

## Leads refutados

- **«Las cabeceras de la coautora son tokens opacos, así que el agrupado no funcionaría».** Falso: el
  token opaco es solo el id; la especie va detrás del `|`. Su `table.csv` tiene 1.703 grupos y
  `split_xy` devuelve grupos.
- **«`attrs` se pierde al seleccionar columnas en `split_xy`, así que `provenance` no llegaría al
  config».** Comprobado: pandas lo propaga y llega. El `provenance: null` del run completo tiene otra
  causa, ya conocida: reutilizó una tabla cuyo `.meta.json` es anterior a esa funcionalidad.
- **«El corte podría estar en un borde de la rejilla de candidatos».** Ya no existe rejilla de
  candidatos: los cortes salen de las curvas exactas.

## Tabla de números

| Run | Modelo | Valor | Reportado | Recomputado | Disposición |
|---|---|---|---|---|---|
| balanceado | xgboost | corte F1 / F1 OOF | 0,5860 | 0,98737321465535 | PASS |
| balanceado | xgboost | F1 test | 0,987528 | 0,987528 | PASS |
| balanceado | random_forest | F1 test | 0,978863 | 0,978863 | PASS |
| balanceado | svm | F1 test | 0,980257 | 0,980257 | PASS |
| completo | xgboost | corte F1 | 0,492562 | óptimo confirmado | PASS |
| completo | xgboost | F1 test | 0,961368 | 0,961368 | PASS |
| completo | xgboost | corte Youden | 0,000447 | 0,000447 | PASS (criterio inadecuado) |
| completo | — | exclusiones IUPAC | 7 de 4.254.371 | 7 | PASS |

## Qué se ejecutó

```
python3 scripts/inventory_ml.py backend/app/training     -> 8 archivos, 29 llamadas, 0 banderas
python3 -m pytest tests/test_audit_validity.py -q        -> 14 passed in 359s
python3 -I tests/recompute_cutoffs.py <run>              -> 4/4 PASS
reconstrucción desde per_species_*.csv                   -> 4/4 PASS, delta <= 1,1e-16
```

Entorno: `00_environment.txt`. Los runs reales **no** se relanzaron.
