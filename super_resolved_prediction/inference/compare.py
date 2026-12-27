"""Score a building map against Overture Maps footprints (Google, Microsoft and OSM buildings).

    uv run python -m super_resolved_prediction.inference.compare outputs/cordoba_edificios.tif

The footprints are themselves mostly machine-made, so the scores measure agreement with an open
reference, not accuracy against ground truth.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds

# Overture keeps about two months of releases: pass --release when this one is gone.
RELEASE = "2026-12-16.0"
THRESHOLDS = (0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90)  # percent; 0 = everything is building
NODATA = 255


def overture_buildings(
    bounds: tuple[float, float, float, float], release: str
) -> gpd.GeoDataFrame:
    """Overture building footprints that touch a lon/lat box, with the dataset of each."""
    options: dict = {"anonymous": True, "region": "us-west-2"}
    if proxy := os.environ.get("HTTPS_PROXY"):
        options["proxy_options"] = proxy
    if ca := os.environ.get("CURL_CA_BUNDLE"):
        options["tls_ca_file_path"] = ca
    dataset = ds.dataset(
        f"overturemaps-us-west-2/release/{release}/theme=buildings/type=building/",
        filesystem=pyarrow.fs.S3FileSystem(**options),
        format="parquet",
    )
    west, south, east, north = bounds
    inside = (
        (pc.field("bbox", "xmin") < east)
        & (pc.field("bbox", "xmax") > west)
        & (pc.field("bbox", "ymin") < north)
        & (pc.field("bbox", "ymax") > south)
    )
    table = dataset.to_table(filter=inside, columns=["geometry", "sources"])
    sources = [s[0]["dataset"] for s in table["sources"].to_pylist()]
    geometry = gpd.GeoSeries.from_wkb(
        table["geometry"].to_numpy(zero_copy_only=False), crs="EPSG:4326"
    )
    return gpd.GeoDataFrame({"dataset": sources, "geometry": geometry})


def scores(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Pixel precision, recall, F1 and IoU of two boolean arrays."""
    hits = int((predicted & reference).sum())
    found, real = int(predicted.sum()), int(reference.sum())
    union = found + real - hits
    return {
        "predicted": found / predicted.size,
        "precision": hits / found if found else 0.0,
        "recall": hits / real if real else 0.0,
        "f1": 2 * hits / (found + real) if found + real else 0.0,
        "iou": hits / union if union else 0.0,
    }


def block_density(values: np.ndarray, valid: np.ndarray, block: int) -> np.ndarray:
    """Mean of ``values`` in each ``block`` x ``block`` cell that is at least half valid."""
    rows, cols = (side // block for side in values.shape)

    def cells(a: np.ndarray) -> np.ndarray:
        return a[: rows * block, : cols * block].reshape(rows, block, cols, block).sum((1, 3))

    count = cells(valid)
    keep = count >= block * block / 2
    return cells(np.where(valid, values, 0))[keep] / count[keep]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("map", type=Path, help="GeoTIFF written by `infer`")
    parser.add_argument("--footprints", type=Path, help="vector file to use instead of Overture")
    parser.add_argument("--release", default=RELEASE, help="Overture release")
    args = parser.parse_args(argv)

    with rasterio.open(args.map) as src:
        percent = src.read(2)
        crs, transform, resolution = src.crs, src.transform, src.res[0]
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    if args.footprints:
        buildings = gpd.read_file(args.footprints)
    else:
        buildings = overture_buildings(bounds, args.release)
        print(f"{len(buildings)} footprints: {dict(Counter(buildings['dataset']))}")
    shapes = buildings.to_crs(crs.to_wkt()).geometry
    reference = rasterize(shapes, out_shape=percent.shape, transform=transform).astype(bool)
    valid = percent != NODATA

    print(f"Reference built fraction: {reference[valid].mean():.1%}")
    print("threshold predicted precision recall    f1   iou")
    for threshold in THRESHOLDS:
        s = scores(percent[valid] >= threshold, reference[valid])
        print(
            f"{threshold / 100:9.2f} {s['predicted']:9.1%} {s['precision']:9.1%} "
            f"{s['recall']:6.1%} {s['f1']:5.3f} {s['iou']:5.3f}"
        )
    print("Density correlation (Pearson r) of mean probability against reference:")
    for metres in (30, 100):
        block = round(metres / resolution)
        mean = block_density(percent / 100, valid, block)
        r = np.corrcoef(mean, block_density(reference, valid, block))[0, 1]
        print(f"  {metres:4d} m cells: r = {r:.2f} ({mean.size} cells)")


if __name__ == "__main__":
    main()
