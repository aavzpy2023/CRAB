# Plan de correcciones — ordenado por impacto en el artículo

Ninguna corrección exige relanzar los runs. Eso es la conclusión principal: el código está bien; lo
que falta es una frase en Métodos y cuatro retoques que no mueven ningún número publicado.

## 1. Declarar el diseño de los dos experimentos (C1) — solo redacción

**Qué:** en Métodos, decir que el algoritmo se eligió en el experimento balanceado y que el run
completo caracteriza ese algoritmo, no lo selecciona.

**Por qué:** los 30.196 ncRNA del balanceado son todo `ncRNA.fasta`, así que ~6.041 de ellos están en
el test del run completo. Un revisor de reproducibilidad lo va a ver en el `provenance`.

**Qué NO hacer:** no relanzar nada. El ganador no cambia (el SVM ni escala a 4,28 M de filas) y la
cifra del balanceado está limpia.

**Relanzar después:** nada. **Regenerar:** nada.

## 2. `--models` del run completo, derivado del balanceado

**Qué:** en `run_experiment.sh`, separar las dos fases y que la segunda lea el modelo con mayor `f1`
del `results.csv` de la primera, en vez de llevar `xgboost` escrito a mano.

**Por qué:** es lo que el usuario pidió y lo que hace honesto el script de cara al standalone: hoy
codifica la conclusión en lugar de derivarla. **No arregla C1**, solo lo hace explícito.

**Cuidado:** la fase completa debe poder correrse sola, con el ganador pasado a mano, para quien
descargue solo la muestra de Zenodo y no tenga el FASTA de 4,18 GB.

**Relanzar después:** nada. **Regenerar:** nada.

## 3. El agrupado, que falle en vez de desactivarse (hallazgo 1)

**Qué:** en `dataset.split_xy`, lanzar `ValueError` cuando falte alguna especie, o descartar esas filas
y contarlas en `parse_stats`, en lugar de poner `groups=None`.

**Por qué:** hoy una sola cabecera no reconocida convierte el run entero en una partición aleatoria, y
eso infla todas las métricas. No pasó en estos runs, pero es la clase de fallo que no se nota.

**Prueba:** `tests/test_audit_validity.py::test_one_missing_group_silently_disables_grouping` (habrá
que invertir su expectativa al corregirlo).

**Relanzar después:** nada; ambos runs están verificados como agrupados.

## 4. Desambiguar las dos columnas `eligible` (hallazgo 2)

**Qué:** renombrar la de `species_counts.csv` a `eligible_overall`, y decir en el pie de la tabla por
especie que sus métricas son del test.

**Por qué:** 315 especies frente a 1.709 en el run balanceado. Es la cifra más fácil de citar mal.

## 5. Retoques menores

- `tuning.tune`: recalcular `edge_params` sobre la rejilla ampliada (hallazgo 3). Nunca se disparó.
- `cli.py:103`: calcular `k` sobre los registros conservados (hallazgo 4). Aquí hubo 0 rechazos.
- Publicar un lock de dependencias con el registro de Zenodo (hallazgo 5). `run_config.versions` ya
  documenta lo que se usó: Python 3.11.18, sklearn 1.9.1, xgboost 3.2.0, numpy 2.4.6, pandas 3.1.2.
- Opcional: guardar las puntuaciones del test junto a `oof/<model>.npz` (hallazgo 7).

## 6. Pruebas que conviene conservar

De las 14 de `tests/test_audit_validity.py`, estas valen como regresión permanente y hoy no están en
`backend/tests/`:

- disjunción por especie en la partición externa **y** en los pliegues internos;
- el espía que comprueba que ninguna fila de test llega a un ajuste;
- el corte maximiza F1 a prevalencias 50 %, 5 % y 0,5 % (guarda el bug de los cuantiles);
- `score > corte` ≡ `score >= umbral de la curva`;
- uniformidad y reproducibilidad del muestreo por reservorio;
- determinismo de `compare_models` bajo semilla fija.
