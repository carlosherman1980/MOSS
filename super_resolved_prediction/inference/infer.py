"""Building map of a polygon from a Sentinel-2 L2A series, with a MOSS-Lite checkpoint.

    uv run infer examples/cordoba_centro.geojson --ckpt checkpoints/MOSS-Lite_USBuildings.ckpt \
        --start 2025-01-01 --end 2025-12-31 --out outputs/cordoba_buildings.tif
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import cast

import geopandas as gpd
import numpy as np
import rasterio
import torch
from affine import Affine
from rasterio.features import geometry_mask
from torch import Tensor

from super_resolved_prediction.datamodules.geosr import (
    GEOSR_S2_MEAN,
    GEOSR_S2_STD,
    GeoSRTransforms,
)
from super_resolved_prediction.datasets.geosr import GEOSR_TASK_SPECS, GeoSRSample
from super_resolved_prediction.inference import sentinel2
from super_resolved_prediction.models.moss.moss_lite import MOSSLiteLitModule
from super_resolved_prediction.utils.dataset import evenly_spaced_frame_cap

log = logging.getLogger(__name__)

SPEC_KEY = "us_buildings"
SPEC = GEOSR_TASK_SPECS[SPEC_KEY]
TILE = SPEC.input_size[0]  # 60 input pixels, the training patch (600 m)
# 48 pixels of stride: the 12 of overlap are exactly 200 output pixels at 0.6 m.
STRIDE = 48
NODATA = 255
MAX_AOI_KM2 = 25.0

# ``(T, 10, TILE, TILE)`` normalized frames and ``(T,)`` days of year to output probabilities.
Predictor = Callable[[Tensor, Tensor], Tensor]


def load_predictor(ckpt: Path, device: str) -> Predictor:
    """Building probability of a MOSS-Lite USBuildings checkpoint.

    Lightning checkpoints are pickles: loading one runs code, so only load a trusted file.
    """
    module = MOSSLiteLitModule.load_from_checkpoint(
        ckpt,
        map_location="cpu",
        weights_only=False,
        strict=False,
        compile=False,
        fid_metric=False,
    )
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    missing = sorted(k for k in module.state_dict() if k.startswith("model.") and k not in saved)
    if missing:
        raise ValueError(f"{ckpt} lacks {len(missing)} model weights, e.g. {missing[:3]}")
    if (module.num_classes, module.target_gsd) != (SPEC.num_classes, SPEC.target_gsd):
        raise ValueError(
            f"{ckpt} is not a USBuildings model: {module.num_classes} classes "
            f"at {module.target_gsd} m"
        )
    module.eval().to(device)
    side = round(TILE * SPEC.input_gsd / SPEC.target_gsd)

    @torch.inference_mode()
    def predict(s2: Tensor, doy: Tensor) -> Tensor:
        logits = module(s2[None].to(device), (side, side), doy[None].to(device))
        return torch.sigmoid(logits[0, 0]).cpu()

    return predict


def blend_weights(side: int, overlap: int) -> np.ndarray:
    """2D weights with linear ramps over the overlap of neighbouring tiles."""
    ramp = np.minimum(1.0, (np.arange(side) + 0.5) / overlap)
    profile = np.minimum(ramp, ramp[::-1]).astype(np.float32)
    return np.outer(profile, profile)


def predict_window(predict: Predictor, s2: Tensor, doy: Tensor) -> np.ndarray:
    """Tile a ``(T, C, H, W)`` window and blend the tiles on the output grid."""
    scale = SPEC.input_gsd / SPEC.target_gsd
    height, width = s2.shape[-2:]
    side = round(TILE * scale)
    weights = blend_weights(side, round((TILE - STRIDE) * scale))
    total = np.zeros((round(height * scale), round(width * scale)), np.float32)
    norm = np.zeros_like(total)
    rows, cols = range(0, height - TILE + 1, STRIDE), range(0, width - TILE + 1, STRIDE)
    for index, (row, col) in enumerate((r, c) for r in rows for c in cols):
        log.info("Tile %d/%d", index + 1, len(rows) * len(cols))
        probability = predict(s2[..., row : row + TILE, col : col + TILE], doy).numpy()
        out = (slice(round(row * scale), round(row * scale) + side),
               slice(round(col * scale), round(col * scale) + side))  # fmt: skip
        total[out] += probability * weights
        norm[out] += weights
    return total / norm


def read_polygon(path: Path) -> gpd.GeoSeries:
    """The polygons of a vector file, merged, in WGS84."""
    frame = gpd.read_file(path)
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    merged = frame.to_crs("EPSG:4326").dissolve().geometry
    if merged.geom_type.iloc[0] not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"{path} holds no polygon")
    return merged


def write_map(
    path: Path,
    probability: np.ndarray,
    window: sentinel2.Window,
    polygon: gpd.GeoSeries,
    threshold: float,
    tags: dict[str, str],
) -> None:
    """Two uint8 bands cropped to the polygon: class (0/1) and probability (%)."""
    transform = window.transform * Affine.scale(SPEC.target_gsd / SPEC.input_gsd)
    shape = polygon.to_crs(window.crs.to_wkt())
    left, bottom, right, top = shape.total_bounds
    col0, row0 = (int(np.floor(v)) for v in ~transform * (left, top))
    col1, row1 = (int(np.ceil(v)) for v in ~transform * (right, bottom))
    crop = probability[row0:row1, col0:col1]
    transform = transform * Affine.translation(col0, row0)
    outside = geometry_mask(shape, crop.shape, transform)
    classes = np.where(outside, NODATA, crop >= threshold).astype(np.uint8)
    percent = np.where(outside, NODATA, np.round(crop * 100)).astype(np.uint8)

    path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(
        driver="GTiff", dtype="uint8", count=2, nodata=NODATA, compress="deflate", tiled=True,
        height=crop.shape[0], width=crop.shape[1], crs=window.crs, transform=transform,
    )  # fmt: skip
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(classes, 1)
        dst.write(percent, 2)
        dst.set_band_description(1, "building (0/1)")
        dst.set_band_description(2, "building probability (%)")
        dst.update_tags(**tags)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("polygon", type=Path, help="GeoJSON (or other vector file) with the area")
    parser.add_argument("--ckpt", type=Path, required=True, help="MOSS-Lite_USBuildings.ckpt")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output GeoTIFF")
    parser.add_argument("--max-cloud", type=float, default=40, help="scene cloud cover, %%")
    parser.add_argument("--max-aoi-cloud", type=float, default=40, help="cloud over the area, %%")
    parser.add_argument("--max-frames", type=int, default=16, help="dates given to the model")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> Path:
    if not args.ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    polygon = read_polygon(args.polygon)
    area_km2 = float(polygon.to_crs(polygon.estimate_utm_crs()).area.iloc[0]) / 1e6
    if area_km2 > MAX_AOI_KM2:
        raise ValueError(f"Area of {area_km2:.1f} km² over the {MAX_AOI_KM2} km² limit")
    predict = load_predictor(args.ckpt, args.device)

    west, south, east, north = (float(v) for v in polygon.total_bounds)
    found = {}
    for tile in sentinel2.candidate_tiles((west, south, east, north)):
        scenes = sentinel2.search_scenes(tile, args.start, args.end, args.max_cloud)
        if scenes:
            found[tile] = scenes
    if not found:
        raise ValueError("No Sentinel-2 scene matches the dates and cloud limit")
    window = sentinel2.aoi_window(
        (west, south, east, north), {t: s[0] for t, s in found.items()}, TILE, STRIDE
    )
    scenes = [s for s in found[window.tile] if sentinel2.usable(s, window, args.max_aoi_cloud)]
    if not scenes:
        raise ValueError(f"No clear scene over the area in tile {window.tile}")
    keep = evenly_spaced_frame_cap(
        torch.arange(len(scenes)), np.arange(len(scenes)), args.max_frames
    )[1]
    scenes = [scenes[i] for i in keep]
    log.info("Tile %s, %d dates, %.2f km²", window.tile, len(scenes), area_km2)

    sample = GeoSRTransforms(
        train=False, s2_mean=GEOSR_S2_MEAN[SPEC_KEY], s2_std=GEOSR_S2_STD[SPEC_KEY]
    )(
        cast(
            GeoSRSample,  # no labels at inference: the transforms only read these two keys
            {
                "s2": torch.from_numpy(sentinel2.read_series(scenes, window)),
                "date_s2": np.array([s.day for s in scenes], dtype="datetime64[ns]"),
            },
        )
    )
    probability = predict_window(predict, sample["s2"], sample["temporal_enc_s2"])

    tags = {
        "MODEL": f"MOSS-Lite USBuildings, sha256 {sha256(args.ckpt)}",
        "ATTRIBUTION": "MOSS (c) 2026 Gatien Chenu, https://github.com/gatienc/MOSS",
        "USE_RESTRICTIONS": "DBE 1.0: no military, defense, surveillance, policing or "
        "extractive-industry use. Applies downstream.",
        "SOURCE": "Contains modified Copernicus Sentinel data",
        "VALIDATION": "Not validated outside the United States",
    }
    write_map(args.out, probability, window, polygon, args.threshold, tags)
    provenance = {
        "tile": window.tile,
        "area_km2": round(area_km2, 3),
        "threshold": args.threshold,
        "scenes": [
            {"id": s.scene_id, "cloud_cover": s.cloud_cover, "baseline": s.baseline}
            for s in scenes
        ],
        **tags,
    }
    args.out.with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    log.info("Wrote %s", args.out)
    return args.out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    run(parse_args())


if __name__ == "__main__":
    main()
