# Inferencia sobre un polígono (Argentina, edificios)

Primera versión: polígono + serie Sentinel-2 L2A → GeoTIFF de edificios a 0,6 m, con **MOSS-Lite USBuildings**.

> **Sin validar en Argentina.** El modelo se entrenó con datos de EE.UU. y en las pruebas en Córdoba subdetecta (ver "Estado").

## Uso

```bash
uv sync
uvx --from huggingface-hub hf download gatienc/MOSS MOSS-Lite_USBuildings.ckpt --local-dir checkpoints
uv run infer examples/cordoba_centro.geojson \
  --ckpt checkpoints/MOSS-Lite_USBuildings.ckpt \
  --start 2025-01-01 --end 2025-12-31 \
  --out outputs/cordoba_edificios.tif
```

Un `.ckpt` de Lightning es un pickle: cargarlo ejecuta código. Usar solo archivos de origen confiable.

## Google Colab

Notebook: [`notebooks/colab_cordoba.ipynb`](notebooks/colab_cordoba.ipynb) ([abrir en Colab](https://colab.research.google.com/github/carlosherman1980/MOSS/blob/claude/project-thread-kxu236/notebooks/colab_cordoba.ipynb); tras el merge, usar `main`). No fue ejecutado en Colab todavía.

| GPU | Acceso | Para este flujo |
| --- | --- | --- |
| T4 | Plan gratuito, sujeto a disponibilidad | Debería alcanzar |
| G4 (RTX PRO 6000, 96 GB) | Según reportes de agosto–septiembre 2026, solo Pro+ / Ultra ([fuente secundaria](https://fourweekmba.com/ai-google-ai-pro-covers-6-people-colab-limits-its-96gb-gpu/)); verificar en tu cuenta | Sobredimensionada |

El lockfile trae torch 2.14 con CUDA 13; la compatibilidad con el driver de Colab no está verificada (la celda de control lo muestra).

## Salida

| Archivo | Contenido |
| --- | --- |
| `*.tif` banda 1 | Clase: 0 fondo, 1 edificio, 255 fuera del polígono |
| `*.tif` banda 2 | Probabilidad de edificio (%) |
| `*.json` | Tile, escenas usadas, umbral, sha256 del checkpoint, restricciones de uso |

CRS: la UTM del tile Sentinel-2. Una GSD de 0,6 m **no** significa resolución efectiva de 0,6 m: la entrada es de 10 m.

## Flujo y supuestos

| Paso | Implementación | Supuesto |
| --- | --- | --- |
| Escenas | Bucket público `sentinel-cogs` (AWS), sin API STAC | Nube de escena ≤ 40 %, como en entrenamiento |
| Filtro local | Banda SCL: nodata ≤ 1 % y nube ≤ 40 % sobre la zona | No está en el paper; `--max-aoi-cloud 100` lo desactiva |
| Fechas | Hasta 16, equiespaciadas | El paper reporta meseta de F1 desde ~10; `--max-frames 40` usa más |
| Bandas | B02–B08, B8A, B11, B12; 20 m → 10 m bilineal | El método de remuestreo de entrenamiento no está verificado |
| Offset baseline ≥ 04.00 | Se resta 1000 solo si el proveedor no lo aplicó | — |
| Normalización y fecha | La misma transformación de GeoSR (z-score, day-of-year) | No se corrige la estacionalidad austral |
| Teselado | Parches de 60×60 px (600 m), solape de 120 m con mezcla lineal | — |

Límites de esta versión: polígono ≤ 25 km², contenido en un solo tile MGRS, solo MOSS-Lite (no MOSS-Flow).

## Cómputo

No requiere GPU para zonas chicas. En 4 vCPU sin GPU, Córdoba (~1 km², 16 fechas, 9 parches) tardó ~80 s en total, ~2 s por parche de inferencia. Con `--device cuda` usa GPU. El paper reporta 8,7 Mpx/s para MOSS-Lite en una H100 (USBuildings).

## Estado

- Ejecutado de punta a punta con `MOSS-Lite_USBuildings.ckpt` (sha256 `ea10207c…0a27a07`) sobre ~1 km² del centro de Córdoba, 16 fechas de 2025, CPU.
- Resultado: 9,7 % del área clasificada como edificio (umbral 0,5). Por inspección visual **subdetecta claramente** en este tejido denso: no usar todavía para planificación RF.

### Comparación con footprints abiertos

```bash
uv run python -m super_resolved_prediction.inference.compare outputs/cordoba_edificios.tif
```

Referencia: Overture Maps `2026-12-16.0`, 2.210 polígonos (Google Open Buildings 1.862, Microsoft 189, OSM 159). Cubren 36,4 % del piloto.

| Umbral | Área predicha | Precision | Recall | F1 | IoU |
| --- | --- | --- | --- | --- | --- |
| 0,00 (todo edificio) | 100 % | 36,4 % | 100 % | 0,534 | 0,364 |
| 0,05 | 26,8 % | 45,9 % | 33,8 % | 0,390 | 0,242 |
| 0,30 | 13,8 % | 48,7 % | 18,5 % | 0,269 | 0,155 |
| 0,50 | 9,7 % | 50,6 % | 13,6 % | 0,214 | 0,120 |
| 0,90 | 3,1 % | 56,9 % | 4,8 % | 0,088 | 0,046 |

- Ningún umbral de 0,05 a 0,90 supera en F1 a marcar todo como edificio: **bajar el umbral no lo arregla**.
- Correlación de densidad edificada (Pearson r): 0,29 en celdas de 30 m; 0,50 en 100 m.
- Desplazar la referencia ~5 m en cada eje sube la precision de 50 % a 55 % (menos de un píxel de entrada): no se ve un error grueso de georreferenciación.
- Límites: la referencia es mayormente generada por ML (no es verdad de terreno), sus fechas pueden diferir de las imágenes, y son ~1 km² por zona.

### Casas bajas y control en EE.UU.

Mismo flujo, mismas fechas (2025) y mismo checkpoint. El control es un suburbio de Plano, Texas (referencia: 803 polígonos OSM, 12 Microsoft).

| Zona (~1 km²) | Edificado (ref.) | Precision @0,5 | Recall @0,5 | Mejor F1 (umbral) | F1 "todo edificio" | r 100 m |
| --- | --- | --- | --- | --- | --- | --- |
| Córdoba centro | 36,4 % | 50,6 % | 13,6 % | 0,390 (0,05) | 0,534 | 0,50 |
| Córdoba, Cerro de las Rosas (`examples/cordoba_cerro.geojson`) | 28,7 % | 40,7 % | 15,9 % | 0,391 (0,05) | 0,446 | 0,22 |
| Plano, TX (control) | 24,5 % | 73,7 % | 57,1 % | 0,701 (0,10) | 0,394 | 0,84 |

- El flujo recupera señal útil en un suburbio estadounidense: la falla en Córdoba no se explica por un error grueso del pipeline ni solo por la densidad. La causa probable es el cambio de dominio (no aislada: techos, morfología, estacionalidad, y la distinta fuente de la referencia).
- En las tres zonas, desplazar la referencia ~4–7 m mejora la precision 5–8 puntos; no se corrigió.

## Recomendación sobre fine-tuning

| Objetivo | Recomendación |
| --- | --- |
| Tener huellas de edificios para planificación RF hoy | **No hacer fine-tuning**: usar footprints abiertos (Overture / Google Open Buildings) |
| Investigación o docencia, o zonas/fechas sin footprints confiables | **Sí conviene probarlo** (MOSS-Lite), con criterio de éxito fijado antes |

Si se hace: etiquetas de footprints abiertos sobre varias ciudades argentinas, dejando ciudades enteras fuera para test; medir contra una muestra revisada a mano, porque las etiquetas generadas por ML limitan y sesgan el resultado.

## Huellas y alturas con Google Open Buildings (recomendado para RF)

```bash
uv run python -m super_resolved_prediction.inference.open_buildings \
  examples/cordoba_centro.geojson --out outputs/ob_centro
```

| Salida | Contenido |
| --- | --- |
| `*_buildings.geojson` | Huellas v3 con `confidence`, `height_median_m`, `height_p90_m` |
| `*_height.tif` | Banda 1: altura sobre terreno (m); banda 2: presencia 0–1. UTM, 0,5 m |

No requiere GPU ni cuenta. La primera corrida descarga ~486 MB (shard de huellas de la región) a `data/open_buildings/`.

| Dato | Detalle |
| --- | --- |
| Cobertura | Argentina figura en v3; 2.5D cubre Latinoamérica ([v3](https://sites.research.google/open-buildings/), [2.5D](https://sites.research.google/gr/open-buildings/temporal)) |
| Fecha | Huellas: inferencia de mayo 2023. Alturas: capa 2023 (última publicada) |
| Licencia | CC BY 4.0 u ODbL 1.0, a elección |
| Resolución de alturas | Efectiva ~4 m; tope 100 m |
| Error de altura publicado | MAE 1,5 m, evaluado solo en Norteamérica, Europa y Japón |

| Piloto (~1 km²) | Edificios (conf. ≥ 0,65) | Con conf. ≥ 0,8 | Altura mediana / p90 / máx. |
| --- | --- | --- | --- |
| Centro | 3.213 | 1.012 | 12 / 40 / 83 m |
| Cerro de las Rosas | 4.757 | 1.675 | 4 / 6 / 22 m |

- **No usar** `--min-confidence 0.8` sin revisar: contra huellas Microsoft, la coincidencia por objeto cae de ~70–75 % a ~33 %.
- Alturas en el centro contra pisos cargados en OSM (83 edificios, suponiendo 3 m por piso): MAE 11 m, sesgo +4 m. No es verdad de terreno, pero indica que **no asumir el error de 1,5 m** acá. En Cerro de las Rosas no hay dato para contrastar.
- La comparación de MOSS contra Overture no es independiente de Google: ~80–85 % de esas huellas vienen de Open Buildings.

## Licencia

Código y checkpoints: [DBE 1.0](LICENSE). Prohíbe usos militares, de defensa, vigilancia, policiales y extractivos, y obliga a citar al autor y a trasladar la restricción a los derivados (el GeoTIFF la lleva en sus tags). La model card en Hugging Face declara **MIT** (copia consultada del 2026-12-16), en contradicción con el repositorio: hasta aclararlo con el autor, tratar como DBE 1.0.
