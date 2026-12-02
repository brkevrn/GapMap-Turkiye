import pandas as pd
import pytest

from gapmap.ookla import (
    AGG_COLUMNS,
    COMBINE_COLUMNS,
    add_centroids,
    aggregate_to_h3,
    combine_periods,
    combine_periods_recency,
    filter_bbox,
    ookla_url,
)


def test_url_pattern_and_validation():
    assert ookla_url("fixed", 2025, 4).endswith(
        "type=fixed/year=2025/quarter=4/2025-10-01_performance_fixed_tiles.parquet"
    )
    assert ookla_url("mobile", 2025, 1).endswith(
        "type=mobile/year=2025/quarter=1/2025-01-01_performance_mobile_tiles.parquet"
    )
    with pytest.raises(ValueError, match="kind"):
        ookla_url("satellite", 2025, 1)
    with pytest.raises(ValueError, match="quarter"):
        ookla_url("fixed", 2025, 5)


def test_add_centroids_tile_xy_and_wkt_fallback():
    df_xy = pd.DataFrame({"tile_x": [30.5], "tile_y": [39.7], "tile": ["POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"]})
    out_xy = add_centroids(df_xy)
    assert out_xy.loc[0, "lon"] == pytest.approx(30.5)
    assert out_xy.loc[0, "lat"] == pytest.approx(39.7)

    df_wkt = pd.DataFrame({"tile": ["POLYGON ((30.0 39.0, 31.0 39.0, 31.0 40.0, 30.0 40.0, 30.0 39.0))"]})
    out_wkt = add_centroids(df_wkt)
    assert out_wkt.loc[0, "lon"] == pytest.approx(30.5)
    assert out_wkt.loc[0, "lat"] == pytest.approx(39.5)


def test_filter_bbox():
    df = pd.DataFrame({"lon": [20.0, 30.5, 50.0], "lat": [39.0, 39.7, 39.0]})
    out = filter_bbox(df, [25.5, 35.7, 45.0, 42.2])
    assert len(out) == 1 and out.iloc[0]["lon"] == pytest.approx(30.5)


def test_test_weighted_mean_and_valid_cells_clip():
    # Two tiles in the same hex: 20 Mb/s with 1 test, 5 Mb/s with 3 tests -> 8.75 Mb/s
    df = pd.DataFrame({
        "lat": [39.776, 39.7761, 41.01],
        "lon": [30.520, 30.5201, 28.97],
        "avg_d_kbps": [20000, 5000, 90000],
        "avg_u_kbps": [4000, 1000, 20000],
        "avg_lat_ms": [20, 40, 10],
        "tests": [1, 3, 5],
        "devices": [1, 2, 4],
    })
    out_all = aggregate_to_h3(df, 7)
    assert len(out_all) == 2
    esk_h3 = out_all.loc[out_all["tests"] == 4, "h3"].iloc[0]
    out_clipped = aggregate_to_h3(df, 7, valid_cells={esk_h3})
    assert len(out_clipped) == 1
    assert out_clipped.loc[0, "download_kbps"] == pytest.approx(8750)
    assert out_clipped.loc[0, "tests"] == 4


def test_empty_and_zero_test_guards():
    empty = pd.DataFrame(columns=["lat", "lon", "avg_d_kbps", "avg_u_kbps", "avg_lat_ms", "tests", "devices"])
    assert list(aggregate_to_h3(empty, 7).columns) == AGG_COLUMNS
    zero_tests = pd.DataFrame({
        "lat": [39.77], "lon": [30.52], "avg_d_kbps": [10000], "avg_u_kbps": [2000],
        "avg_lat_ms": [20], "tests": [0], "devices": [0],
    })
    assert aggregate_to_h3(zero_tests, 7).empty
    assert list(combine_periods([]).columns) == COMBINE_COLUMNS


def test_combine_periods_is_test_weighted():
    q1 = pd.DataFrame({
        "h3": ["a"], "download_kbps": [20000.0], "upload_kbps": [1.0], "latency_ms": [10.0],
        "tests": [1], "devices": [1], "n_tiles": [1],
    })
    q2 = pd.DataFrame({
        "h3": ["a", "b"], "download_kbps": [5000.0, 7000.0], "upload_kbps": [1.0, 1.0],
        "latency_ms": [30.0, 5.0], "tests": [3, 2], "devices": [2, 1], "n_tiles": [1, 1],
    })
    out = combine_periods([q1, q2]).set_index("h3")
    assert out.loc["a", "download_kbps"] == pytest.approx(8750)
    assert out.loc["a", "tests"] == 4 and out.loc["a", "n_periods"] == 2
    assert out.loc["b", "n_periods"] == 1


def test_combine_periods_recency_preserves_fresh_fiber_and_stabilizes_low_test():
    # Cell 'fiber25': 2024 ADSL (8 Mb/s, 40 tests) upgraded to 2025 FTTH (120 Mb/s, 20 tests >= 15) -> keeps 2025!
    # Cell 'rural_low': 2024 (10 Mb/s, 4 tests) + 2025 (14 Mb/s, 2 tests < 15) -> recency-blended!
    # Cell 'only24': 2024-only rural cell -> recovered!
    q24 = pd.DataFrame({
        "h3": ["fiber25", "rural_low", "only24"],
        "download_kbps": [8_000.0, 10_000.0, 6_000.0],
        "upload_kbps": [1_000.0, 1_500.0, 800.0],
        "latency_ms": [40.0, 35.0, 50.0],
        "tests": [40, 4, 6],
        "devices": [10, 2, 3],
        "n_tiles": [1, 1, 1],
    })
    q25 = pd.DataFrame({
        "h3": ["fiber25", "rural_low"],
        "download_kbps": [120_000.0, 14_000.0],
        "upload_kbps": [48_000.0, 2_800.0],
        "latency_ms": [9.0, 28.0],
        "tests": [20, 2],
        "devices": [8, 1],
        "n_tiles": [1, 1],
    })
    out = combine_periods_recency([(q25, 1.0), (q24, 0.4)], recent_override_df=q25, recent_min_tests=15).set_index("h3")
    # Fresh 2025 fiber override preserved exactly
    assert out.loc["fiber25", "download_kbps"] == pytest.approx(120_000.0)
    assert out.loc["fiber25", "upload_ratio"] == pytest.approx(0.40, abs=1e-3)
    assert out.loc["fiber25", "tests"] == 60
    assert out.loc["fiber25", "tests_recent"] == 20
    # Low-test rural cell recency-blended strictly between 10k and 14k (tilted toward 2025)
    assert 11_500.0 < out.loc["rural_low", "download_kbps"] < 13_500.0
    assert out.loc["rural_low", "tests"] == 6
    # 2024-only rural cell recovered
    assert out.loc["only24", "download_kbps"] == pytest.approx(6_000.0)
    assert out.loc["only24", "tests_recent"] == 0


def test_combine_periods_recency_drift_alignment_removes_yoy_shift():
    # Synthetic 30 overlapping >=5-test hexes where 2025 is 1.5x faster than 2024, plus 1 2024-only rural hex
    n_ov = 30
    ov_ids = [f"ov_{i}" for i in range(n_ov)]
    q24 = pd.DataFrame({
        "h3": ov_ids + ["rural_24_only"],
        "download_kbps": [20_000.0] * n_ov + [10_000.0],
        "upload_kbps": [4_000.0] * n_ov + [2_000.0],
        "latency_ms": [25.0] * (n_ov + 1),
        "tests": [10] * n_ov + [6],
        "devices": [5] * (n_ov + 1),
        "n_tiles": [1] * (n_ov + 1),
    })
    q25 = pd.DataFrame({
        "h3": ov_ids,
        "download_kbps": [30_000.0] * n_ov,
        "upload_kbps": [6_000.0] * n_ov,
        "latency_ms": [20.0] * n_ov,
        "tests": [10] * n_ov,
        "devices": [5] * n_ov,
        "n_tiles": [1] * n_ov,
    })
    out = combine_periods_recency(
        [(q25, 1.0), (q24, 0.4)],
        recent_override_df=q25,
        recent_min_tests=5,
        align_drift_to_recent=True,
    ).set_index("h3")
    # 2025 overlapping hexes stay exact (30,000 kbps)
    assert out.loc["ov_0", "download_kbps"] == pytest.approx(30_000.0)
    # 2024-only rural hex (10,000 kbps) is drift-aligned by 1.5x -> 15,000 kbps
    assert out.loc["rural_24_only", "download_kbps"] == pytest.approx(15_000.0, rel=1e-3)
    assert out.loc["rural_24_only", "upload_kbps"] == pytest.approx(3_000.0, rel=1e-3)
