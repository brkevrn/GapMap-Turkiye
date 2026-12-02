import gzip

import pandas as pd

from gapmap.opencellid import (
    clip_cells_to_boundary,
    deduplicate_physical_towers,
    download_url,
    read_cells,
)

ROWS = [
    "LTE,286,1,100,1,0,30.5,39.7,1000,5,1,1600000000,1700000000,0",
    "GSM,286,2,100,2,0,30.6,39.8,1000,5,1,1600000000,1700000000,0",
    "UMTS,286,3,100,5,0,30.7,39.9,1000,5,1,1600000000,1700000000,0",
    "LTE,286,9,100,3,0,30.6,39.8,1000,5,1,1600000000,1700000000,0",
    "LTE,999,1,100,4,0,30.6,39.8,1000,5,1,1600000000,1700000000,0",
    "LTE,286,1,100,6,0,bad_lon,39.7,1000,5,1,1600000000,1700000000,0",
    "LTE,286,1,100,7,0,30.5,999.0,1000,5,1,1600000000,1700000000,0",
]
HEADER = "radio,mcc,net,area,cell,unit,lon,lat,range,samples,changeable,created,updated,averageSignal"


def _write(tmp_path, lines, name="cells.csv.gz"):
    p = tmp_path / name
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return p


def test_download_url():
    assert download_url("abc123", 286) == "https://opencellid.org/ocid/downloads?token=abc123&type=mcc&file=286.csv.gz"


def test_reads_with_and_without_header_and_filters_bad_coords(tmp_path):
    ops = {1: "Turkcell", 2: "Vodafone", 3: "Türk Telekom"}
    for idx, lines in enumerate((ROWS, [HEADER] + ROWS)):
        df = read_cells(_write(tmp_path, lines, f"c{idx}.csv.gz"), 286, ops, ["GSM", "UMTS", "LTE"])
        assert sorted(df["operator"]) == ["Turkcell", "Türk Telekom", "Vodafone"]
        assert df["lat"].notna().all() and df["lon"].notna().all()
        assert df["lat"].between(-90, 90).all()


def test_clip_cells_removes_north_cyprus_and_dedup_collapses_lte_sectors():
    # Box covering mainland Turkey southern coast (lat 36-42), excluding Northern Cyprus (lat ~35.2)
    boundary = {
        "type": "Polygon",
        "coordinates": [[[26.0, 36.0], [44.5, 36.0], [44.5, 42.1], [26.0, 42.1], [26.0, 36.0]]],
    }
    df = pd.DataFrame({
        "radio": ["LTE", "LTE", "LTE", "LTE"],
        "mcc": [286, 286, 286, 286],
        "net": [1, 1, 1, 1],
        "area": [100, 100, 100, 200],
        # Same LTE eNodeB (1000 * 256 + sector 1/2/3) inside Turkey, plus 1 Northern Cyprus tower
        "cell": [256001, 256002, 256003, 512001],
        "lon": [38.0, 38.001, 37.999, 33.36],
        "lat": [38.0, 38.001, 37.999, 35.19],
        "range": [1200, 1800, 1500, 2000],
        "samples": [10, 20, 10, 5],
        "updated": [1700000000, 1700000100, 1700000050, 1700000000],
        "operator": ["Turkcell"] * 4,
    })
    clipped = clip_cells_to_boundary(df, boundary)
    assert len(clipped) == 3 and (clipped["lat"] >= 36.0).all()

    phys = deduplicate_physical_towers(clipped)
    assert len(phys) == 1
    assert phys.loc[0, "samples"] == 40
    assert phys.loc[0, "range"] == 1800
    assert phys.loc[0, "sectors"] == 3
