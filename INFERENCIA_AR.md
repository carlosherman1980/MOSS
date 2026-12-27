# Inferencia sobre un polígono (Argentina, edificios)

Primera versión: polígono + serie Sentinel-2 L2A → GeoTIFF de edificios a 0,6 m, con **MOSS-Lite USBuildings**.

> **Sin validar en Argentina.** El modelo se entrenó con datos de EE.UU. y en la primera prueba en Córdoba subdetecta (ver "Estado").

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
- Sin validación cuantitativa. Causa no determinada (hipótesis: cambio de dominio EE.UU. → centro urbano argentino, umbral, estacionalidad).
- Siguiente paso: contrastar contra footprints abiertos (precision/recall/F1 y barrido de umbral).

## Licencia

Código y checkpoints: [DBE 1.0](LICENSE). Prohíbe usos militares, de defensa, vigilancia, policiales y extractivos, y obliga a citar al autor y a trasladar la restricción a los derivados (el GeoTIFF la lleva en sus tags). La model card en Hugging Face declara **MIT** (copia consultada del 2026-12-16), en contradicción con el repositorio: hasta aclararlo con el autor, tratar como DBE 1.0.
