"""Building footprints with estimated heights over a polygon, from Google Open Buildings.

    uv run python -m super_resolved_prediction.inference.open_buildings \
        examples/cordoba_centro.geojson --out outputs/ob_centro

Footprints are Open Buildings v3 (inference of May 2023). Heights come from the 2023 layer of
Open Buildings 2.5D Temporal (4 m effective resolution, relative to ground). Both are offered
under CC BY 4.0 or ODbL 1.0 and are read anonymously from Google Cloud Storage.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import logging
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds

from super_resolved_prediction.inference.infer import read_polygon
from super_resolved_prediction.inference.sentinel2 import GDAL_ENV

log = logging.getLogger(__name__)

STORAGE = "https://storage.googleapis.com"
FOOTPRINTS = f"{STORAGE}/open-buildings-data/v3"
TEMPORAL = f"{STORAGE}/open-buildings-temporal-data/v1"
YEAR = "2023_06_30"  # latest layer of the 2.5D Temporal dataset
PIXEL = 0.5


def parent_token(token: str, level: int) -> str:
    """Token of the S2 ancestor cell at ``level``."""
    cell = int(token.ljust(16, "0"), 16)
    lsb = 1 << (2 * (30 - level))
    return f"{(cell & -lsb) | lsb:016x}".rstrip("0")


def footprint_cells(area: shapely.Geometry) -> list[str]:
    """Level 4 S2 tokens of the footprint files that cover an area."""
    csv.field_size_limit(10**9)
    with urllib.request.urlopen(f"{FOOTPRINTS}/score_thresholds_s2_level_4.csv") as response:
        rows = csv.DictReader(io.TextIOWrapper(response, "utf-8"))
        return [r["s2_token"] for r in rows if shapely.from_wkt(r["geometry"]).intersects(area)]


def download(url: str, path: Path) -> Path:
    if not path.is_file():
        log.info("Downloading %s", url)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path


def read_footprints(path: Path, area: shapely.Geometry, min_confidence: float) -> gpd.GeoDataFrame:
    """Footprints of one gzipped CSV shard that touch ``area``."""
    west, south, east, north = area.bounds
    margin = 0.002  # about 200 m: the centroid of a large building can lie outside the area
    rows = []
    with gzip.open(path, "rt", newline="") as file:
        for row in csv.DictReader(file):
            if (
                south - margin <= float(row["latitude"]) <= north + margin
                and west - margin <= float(row["longitude"]) <= east + margin
                and float(row["confidence"]) >= min_confidence
            ):
                shape = shapely.from_wkt(row["geometry"])
                if shape.intersects(area):
                    rows.append((float(row["confidence"]), row["geometry"]))
    return gpd.GeoDataFrame(
        {
            "confidence": [c for c, _ in rows],
            "geometry": gpd.GeoSeries.from_wkt([g for _, g in rows], crs="EPSG:4326"),
        }
    )


def height_tiles(manifest: dict, bounds: tuple[float, float, float, float]) -> list[str]:
    """URLs of the manifest tiles that overlap a box in the manifest's UTM zone."""
    left, bottom, right, top = bounds
    prefix = manifest["uriPrefix"].replace("gs://", f"{STORAGE}/")
    urls = []
    for tileset in manifest["tilesets"]:
        for source in tileset["sources"]:
            t, size = source["affineTransform"], source["dimensions"]
            x, y = t["translateX"], t["translateY"]
            if (
                x < right
                and x + size["width"] * t["scaleX"] > left
                and y > bottom
                and y + size["height"] * t["scaleY"] < top
            ):
                urls += [prefix + uri for uri in source["uris"]]
    return urls


def read_heights(
    cells: Sequence[str], epsg: int, bounds: tuple[float, float, float, float], cache: Path
) -> tuple[np.ndarray, np.ndarray, Affine]:
    """Building presence and height (m) on a 0.5 m UTM grid over ``bounds``."""
    left, bottom, right, top = (float(np.round(v / PIXEL) * PIXEL) for v in bounds)
    shape = (round((top - bottom) / PIXEL), round((right - left) / PIXEL))
    presence = np.full(shape, np.nan, np.float32)
    height = np.full(shape, np.nan, np.float32)
    urls: list[str] = []
    for token in sorted({parent_token(c, 2) for c in cells}):
        name = f"{token}_EPSG_{epsg}_{YEAR}.json"
        manifest = json.loads(download(f"{TEMPORAL}/manifests/{name}", cache / name).read_text())
        urls += height_tiles(manifest, (left, bottom, right, top))
    if not urls:
        raise ValueError("Open Buildings 2.5D has no tile over the area")
    for url in urls:
        with rasterio.Env(**GDAL_ENV), rasterio.open(url) as src:
            bands = {name: i + 1 for i, name in enumerate(src.descriptions)}
            window = from_bounds(left, bottom, right, top, src.transform)
            window = Window(
                col_off=round(window.col_off),
                row_off=round(window.row_off),
                width=shape[1],
                height=shape[0],
            )
            for target, band in ((presence, "building_presence"), (height, "building_height")):
                data = src.read(
                    bands[band],
                    window=window,
                    boundless=True,
                    fill_value=np.nan,
                    out_dtype="float32",
                    resampling=Resampling.nearest,
                )
                target[:] = np.where(np.isnan(target), data, target)
    return presence, height, Affine(PIXEL, 0, left, 0, -PIXEL, top)


def add_heights(
    buildings: gpd.GeoDataFrame, height: np.ndarray, transform: Affine
) -> gpd.GeoDataFrame:
    """Median and 90th percentile of the height pixels inside each footprint (UTM geometries)."""
    medians, p90s = [], []
    for shape in buildings.geometry:
        left, bottom, right, top = shape.bounds
        col0, row0 = (max(int(np.floor(v)), 0) for v in ~transform * (left, top))
        col1, row1 = (int(np.ceil(v)) for v in ~transform * (right, bottom))
        crop = height[row0:row1, col0:col1]
        values = np.empty(0, np.float32)
        if crop.size:
            local = transform * Affine.translation(col0, row0)
            values = crop[geometry_mask([shape], crop.shape, local, invert=True)]
            values = values[np.isfinite(values)]
        medians.append(float(np.median(values)) if values.size else np.nan)
        p90s.append(float(np.percentile(values, 90)) if values.size else np.nan)
    return buildings.assign(height_median_m=medians, height_p90_m=p90s)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("polygon", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="output prefix")
    parser.add_argument("--min-confidence", type=float, default=0.65, help="0.65 keeps all")
    parser.add_argument("--cache", type=Path, default=Path("data/open_buildings"))
    args = parser.parse_args(argv)

    polygon = read_polygon(args.polygon)
    area = polygon.iloc[0]
    cells = footprint_cells(area)
    shards = [
        download(
            f"{FOOTPRINTS}/polygons_s2_level_4_gzip/{c}_buildings.csv.gz",
            args.cache / f"{c}_buildings.csv.gz",
        )
        for c in cells
    ]
    frames = [read_footprints(p, area, args.min_confidence) for p in shards]
    frame = frames[0] if len(frames) == 1 else gpd.pd.concat(frames, ignore_index=True)

    utm = polygon.estimate_utm_crs()
    projected = polygon.to_crs(utm)
    west, south, east, north = (float(v) for v in projected.total_bounds)
    presence, height, transform = read_heights(
        cells, utm.to_epsg(), (west, south, east, north), args.cache
    )
    buildings = add_heights(frame.to_crs(utm), height, transform)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    vector = Path(f"{args.out}_buildings.geojson")
    buildings.to_crs("EPSG:4326").to_file(vector, driver="GeoJSON")
    outside = geometry_mask(projected, height.shape, transform)
    profile = dict(
        driver="GTiff", dtype="float32", count=2, nodata=np.nan, compress="deflate", tiled=True,
        height=height.shape[0], width=height.shape[1], crs=utm.to_wkt(), transform=transform,
    )  # fmt: skip
    with rasterio.open(f"{args.out}_height.tif", "w", **profile) as dst:
        for band, (data, label) in enumerate(
            ((height, "building height above ground (m)"), (presence, "building presence 0-1")), 1
        ):
            dst.write(np.where(outside, np.nan, data).astype(np.float32), band)
            dst.set_band_description(band, label)
        dst.update_tags(
            SOURCE="Google Open Buildings 2.5D Temporal 2023, CC BY 4.0 or ODbL 1.0",
            EFFECTIVE_RESOLUTION="4 m",
        )
    heights = buildings["height_median_m"].dropna()
    log.info(
        "%d buildings (%d at confidence >= 0.8); median height %.1f m, p90 %.1f m, max %.1f m",
        len(buildings),
        int((buildings["confidence"] >= 0.8).sum()),
        heights.median(),
        heights.quantile(0.9),
        heights.max(),
    )


if __name__ == "__main__":
    main()
