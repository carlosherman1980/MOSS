"""Sentinel-2 L2A time series over a small area, from the public ``sentinel-cogs`` bucket (AWS).

The bucket is the Element 84 Earth Search mirror: one COG per band and one STAC item JSON per
scene, readable anonymously over HTTPS. No STAC API server is needed.
"""

from __future__ import annotations

import json
import logging
import math
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

from super_resolved_prediction.datasets.geosr import GEOSR_S2_BANDS

log = logging.getLogger(__name__)

BUCKET_URL = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
ROOT_PREFIX = "sentinel-s2-l2a-cogs"
ASSET_OF_BAND = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B05": "rededge1",
    "B06": "rededge2",
    "B07": "rededge3",
    "B08": "nir",
    "B8A": "nir08",
    "B11": "swir16",
    "B12": "swir22",
}
# SCL classes counted as cloud: shadow, medium and high probability cloud, thin cirrus.
SCL_CLOUD = (3, 8, 9, 10)
TILE_PIXELS = 10980  # side of a Sentinel-2 tile at 10 m
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
}

Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class Scene:
    scene_id: str
    day: date
    cloud_cover: float
    baseline: str
    offset_applied: bool
    hrefs: dict[str, str]


@dataclass(frozen=True)
class Window:
    """A block of 10 m pixels of one MGRS tile."""

    tile: str
    crs: rasterio.crs.CRS
    col: int
    row: int
    width: int
    height: int
    transform: Affine  # of the window

    @property
    def bounds(self) -> Bounds:
        left, top = self.transform * (0, 0)
        right, bottom = self.transform * (self.width, self.height)
        return left, bottom, right, top


def mgrs_tile(lon: float, lat: float) -> str:
    """Id of the MGRS 100 km square (the Sentinel-2 tile) holding a WGS84 point.

    Valid between 80°S and 84°N, outside the Norway and Svalbard zone exceptions.
    """
    zone = int((lon + 180) // 6) % 60 + 1
    band = "CDEFGHJKLMNPQRSTUVWX"[min(int((lat + 80) // 8), 19)]
    epsg = (32600 if lat >= 0 else 32700) + zone
    easting, northing, _, _ = transform_bounds("EPSG:4326", f"EPSG:{epsg}", lon, lat, lon, lat)
    column = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")[(zone - 1) % 3][int(easting // 100_000) - 1]
    row = "ABCDEFGHJKLMNPQRSTUV"[(int(northing // 100_000) + (5 if zone % 2 == 0 else 0)) % 20]
    return f"{zone}{band}{column}{row}"


def candidate_tiles(bounds_wgs84: Bounds) -> list[str]:
    """Tiles of the centre and the corners of a lon/lat box, centre first."""
    west, south, east, north = bounds_wgs84
    points = [((west + east) / 2, (south + north) / 2)]
    points += [(lon, lat) for lon in (west, east) for lat in (south, north)]
    return list(dict.fromkeys(mgrs_tile(lon, lat) for lon, lat in points))


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def _scene_ids(tile: str, year: int, month: int) -> list[str]:
    match = re.fullmatch(r"(\d+)([A-Z])([A-Z]{2})", tile)
    assert match, tile
    zone, band, square = match.groups()
    prefix = f"{ROOT_PREFIX}/{zone}/{band}/{square}/{year}/{month}/"
    listing = ET.fromstring(_get(f"{BUCKET_URL}/?list-type=2&prefix={prefix}&delimiter=/"))
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return [
        node.text.rstrip("/")
        for node in listing.findall("s3:CommonPrefixes/s3:Prefix", namespace)
        if node.text
    ]


def _scene(prefix: str) -> Scene | None:
    name = prefix.rsplit("/", 1)[1]
    item = json.loads(_get(f"{BUCKET_URL}/{prefix}/{name}.json"))
    properties = item["properties"]
    if not {*ASSET_OF_BAND.values(), "scl"} <= item["assets"].keys():
        # A few items keep a legacy layout whose offset convention is not stated.
        log.warning("Skipping %s: unexpected item layout", name)
        return None
    hrefs = {band: item["assets"][asset]["href"] for band, asset in ASSET_OF_BAND.items()}
    hrefs["SCL"] = item["assets"]["scl"]["href"]
    return Scene(
        scene_id=name,
        day=date.fromisoformat(properties["datetime"][:10]),
        cloud_cover=float(properties["eo:cloud_cover"]),
        baseline=properties.get("s2:processing_baseline", "00.00"),
        offset_applied=bool(properties.get("earthsearch:boa_offset_applied", False)),
        hrefs=hrefs,
    )


def search_scenes(tile: str, start: date, end: date, max_cloud: float) -> list[Scene]:
    """Scenes of a tile in [start, end] under ``max_cloud`` %, one per acquisition, by date."""
    months = [
        (year, month)
        for year in range(start.year, end.year + 1)
        for month in range(1, 13)
        if (start.year, start.month) <= (year, month) <= (end.year, end.month)
    ]
    with ThreadPoolExecutor(8) as pool:
        prefixes = [p for ids in pool.map(lambda m: _scene_ids(tile, *m), months) for p in ids]
        # Ids end in ``_<sequence>_L2A``: keep the latest processing of each acquisition.
        latest: dict[str, tuple[int, str]] = {}
        for prefix in prefixes:
            acquisition, sequence, _ = prefix.rsplit("/", 1)[1].rsplit("_", 2)
            if acquisition not in latest or int(sequence) > latest[acquisition][0]:
                latest[acquisition] = (int(sequence), prefix)
        scenes = list(pool.map(_scene, [prefix for _, prefix in latest.values()]))
    return sorted(
        (s for s in scenes if s and start <= s.day <= end and s.cloud_cover <= max_cloud),
        key=lambda s: (s.day, s.scene_id),
    )


def window_side(needed: int, tile_size: int, stride: int) -> int:
    """Smallest ``tile_size + k * stride`` that holds ``needed`` pixels."""
    return tile_size + stride * max(0, math.ceil((needed - tile_size) / stride))


def aoi_window(
    bounds_wgs84: Bounds,
    scenes: dict[str, Scene],
    tile_size: int,
    stride: int,
    margin: int = 6,
) -> Window:
    """Window over the area in the first tile of ``scenes`` whose raster holds all of it.

    ``scenes`` maps a tile id to one of its scenes, read for the tile's grid. The window has
    ``margin`` pixels of context and a size that the model tiling covers exactly.
    """
    for tile, scene in scenes.items():
        with rasterio.Env(**GDAL_ENV), rasterio.open(scene.hrefs["B02"]) as src:
            crs, transform = src.crs, src.transform
        left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bounds_wgs84)
        col_min, row_min = ~transform * (left, top)
        col_max, row_max = ~transform * (right, bottom)
        if min(col_min, row_min) < 0 or max(col_max, row_max) > TILE_PIXELS:
            continue
        col_min, row_min = math.floor(col_min) - margin, math.floor(row_min) - margin
        col_max, row_max = math.ceil(col_max) + margin, math.ceil(row_max) + margin
        width = window_side(col_max - col_min, tile_size, stride)
        height = window_side(row_max - row_min, tile_size, stride)
        col = min(max(col_min - (width - (col_max - col_min)) // 2, 0), TILE_PIXELS - width)
        row = min(max(row_min - (height - (row_max - row_min)) // 2, 0), TILE_PIXELS - height)
        return Window(tile, crs, col, row, width, height, transform * Affine.translation(col, row))
    raise ValueError(
        f"No single tile among {list(scenes)} holds the whole area; split the polygon."
    )


def read_on_window(href: str, window: Window, resampling: Resampling) -> np.ndarray:
    """Read a band over ``window`` on the 10 m grid, resampling 20 m bands."""
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        if src.crs != window.crs:
            raise ValueError(f"{href}: CRS {src.crs} differs from the window's {window.crs}")
        return src.read(
            1,
            window=src.window(*window.bounds),
            out_shape=(window.height, window.width),
            resampling=resampling,
            boundless=True,
            fill_value=0,
        )


def usable(scene: Scene, window: Window, max_aoi_cloud: float, max_nodata: float = 0.01) -> bool:
    """Whether the window of a scene is inside the swath and mostly cloud free."""
    scl = read_on_window(scene.hrefs["SCL"], window, Resampling.nearest)
    nodata = float((scl == 0).mean())
    cloud = float(np.isin(scl, SCL_CLOUD).mean())
    return nodata <= max_nodata and cloud * 100 <= max_aoi_cloud


def harmonize(dn: np.ndarray, scene: Scene) -> np.ndarray:
    """Digital numbers without the +1000 offset of processing baseline 04.00, as in training."""
    if scene.offset_applied or scene.baseline < "04.00":
        return dn
    return np.where(dn > 1000, dn - 1000, 0).astype(dn.dtype)


def read_series(scenes: Sequence[Scene], window: Window) -> np.ndarray:
    """``(T, 10, height, width)`` float32 digital numbers in ``GEOSR_S2_BANDS`` order."""

    def read(job: tuple[Scene, str]) -> np.ndarray:
        scene, band = job
        return harmonize(read_on_window(scene.hrefs[band], window, Resampling.bilinear), scene)

    jobs = [(scene, band) for scene in scenes for band in GEOSR_S2_BANDS]
    with ThreadPoolExecutor(8) as pool:
        bands = list(pool.map(read, jobs))
    return (
        np.stack(bands)
        .reshape(len(scenes), len(GEOSR_S2_BANDS), window.height, window.width)
        .astype(np.float32)
    )
