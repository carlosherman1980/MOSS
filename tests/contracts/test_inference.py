"""Offline contracts of area inference: tile ids, tiling, blending and the written GeoTIFF."""

from datetime import date

import geopandas as gpd
import numpy as np
import rasterio
import torch
from affine import Affine
from shapely.geometry import box

from super_resolved_prediction.inference import compare, infer, open_buildings, sentinel2


def test_mgrs_tile_ids_of_argentine_cities():
    assert sentinel2.mgrs_tile(-64.19, -31.42) == "20JLL"  # Córdoba
    assert sentinel2.mgrs_tile(-58.38, -34.60) == "21HUB"  # Buenos Aires


def test_window_side_is_covered_exactly_by_the_tiles():
    for needed in (10, 60, 61, 108, 109, 300):
        side = sentinel2.window_side(needed, infer.TILE, infer.STRIDE)
        assert side >= needed
        assert (side - infer.TILE) % infer.STRIDE == 0


def test_blending_a_constant_prediction_leaves_no_seams():
    calls = []

    def predict(s2, doy):
        calls.append(s2.shape)
        return torch.full((1000, 1000), 0.25)

    probability = infer.predict_window(predict, torch.zeros(2, 10, 108, 60), torch.zeros(2))

    assert calls == [(2, 10, 60, 60)] * 2
    assert probability.shape == (1800, 1000)
    np.testing.assert_allclose(probability, 0.25, rtol=1e-6)


def test_harmonize_removes_the_offset_only_when_still_present():
    dn = np.array([500, 1500], dtype=np.uint16)

    def scene(baseline, applied):
        return sentinel2.Scene("s", date(2025, 1, 1), 0.0, baseline, applied, {})

    np.testing.assert_array_equal(sentinel2.harmonize(dn, scene("05.11", False)), [0, 500])
    np.testing.assert_array_equal(sentinel2.harmonize(dn, scene("05.11", True)), dn)
    np.testing.assert_array_equal(sentinel2.harmonize(dn, scene("02.14", False)), dn)


def test_map_is_georeferenced_and_masked_to_the_polygon(tmp_path):
    crs = rasterio.crs.CRS.from_epsg(32720)
    window = sentinel2.Window(
        "20JLL", crs, 0, 0, 60, 60, Affine(10, 0, 300_000, 0, -10, 6_500_000)
    )
    footprint = gpd.GeoSeries.from_wkt([box(300_060, 6_499_460, 300_540, 6_499_940).wkt], crs=crs)
    polygon = footprint.to_crs("EPSG:4326")

    infer.write_map(
        tmp_path / "map.tif", np.full((1000, 1000), 0.8, np.float32), window, polygon, 0.5, {}
    )

    with rasterio.open(tmp_path / "map.tif") as src:
        assert src.crs == crs
        assert src.res == (0.6, 0.6)
        assert abs(src.bounds.left - 300_060) < 1 and abs(src.bounds.top - 6_499_940) < 1
        classes, percent = src.read()
        centre = (classes.shape[0] // 2, classes.shape[1] // 2)
        assert (classes[centre], percent[centre]) == (1, 80)
        assert set(np.unique(classes)) <= {1, infer.NODATA}


def test_footprint_scores_and_block_density():
    predicted = np.array([[True, True], [False, False]])
    reference = np.array([[True, False], [True, False]])

    s = compare.scores(predicted, reference)

    assert (s["precision"], s["recall"], s["f1"]) == (0.5, 0.5, 0.5)
    assert s["iou"] == 1 / 3
    np.testing.assert_allclose(compare.block_density(reference, np.ones((2, 2), bool), 2), [0.5])


def test_open_buildings_cells_tiles_and_heights():
    assert open_buildings.parent_token("943", 2) == "95"  # Córdoba

    source = {
        "uris": ["a.tif"],
        "affineTransform": {"scaleX": 0.5, "scaleY": -0.5, "translateX": 0, "translateY": 100},
        "dimensions": {"width": 200, "height": 200},
    }
    manifest = {"uriPrefix": "gs://bucket/geotiffs/9", "tilesets": [{"sources": [source]}]}
    urls = open_buildings.height_tiles(manifest, (10, 10, 20, 20))
    assert urls == [f"{open_buildings.STORAGE}/bucket/geotiffs/9a.tif"]
    assert open_buildings.height_tiles(manifest, (200, 10, 210, 20)) == []

    height = np.zeros((20, 20), np.float32)
    height[:10, :10] = 12.0
    buildings = gpd.GeoDataFrame({"geometry": gpd.GeoSeries.from_wkt([box(0, 5, 5, 10).wkt])})
    result = open_buildings.add_heights(buildings, height, Affine(0.5, 0, 0, 0, -0.5, 10))
    assert result["height_median_m"].tolist() == [12.0]
