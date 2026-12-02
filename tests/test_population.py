import numpy as np
import rasterio
from rasterio.transform import from_origin

from gapmap.population import raster_to_h3


def _write_tif(path, array, nodata=-99999):
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1], count=1,
        dtype="float32", crs="EPSG:4326", transform=from_origin(30.5, 39.8, 1 / 1200, 1 / 1200),
        nodata=nodata,
    ) as dst:
        dst.write(array, 1)


def test_raster_sum_is_preserved(tmp_path):
    a = np.full((20, 20), 2.0, dtype="float32")
    a[0, 0] = -99999
    p = tmp_path / "pop.tif"
    _write_tif(p, a)
    out = raster_to_h3(p, 7, rows_per_strip=7)
    assert out["population"].sum() == 2.0 * 399
    assert out["n_pixels"].sum() == 399


def test_raster_valid_cells_and_all_nodata(tmp_path):
    a = np.full((10, 10), -99999.0, dtype="float32")
    p_empty = tmp_path / "empty.tif"
    _write_tif(p_empty, a)
    out_empty = raster_to_h3(p_empty, 7)
    assert out_empty.empty

    b = np.full((10, 10), 3.0, dtype="float32")
    p_full = tmp_path / "full.tif"
    _write_tif(p_full, b)
    out_none = raster_to_h3(p_full, 7, valid_cells=set())
    assert out_none.empty
