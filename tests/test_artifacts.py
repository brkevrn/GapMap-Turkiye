from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gapmap.artifacts import (
    ArtifactManifest,
    load_booster,
    load_manifest,
    save_booster,
    save_manifest,
    validate_feature_list,
)
from gapmap.model import fit


def test_validate_feature_list_blocks_btk_tuik_and_target_leakage():
    ok = validate_feature_list(["population", "dist_lte_km", "sites_5km"])
    assert ok == ["population", "dist_lte_km", "sites_5km"]

    with pytest.raises(ValueError, match="Data leakage"):
        validate_feature_list(["population", "prov_fiber_share"])
    with pytest.raises(ValueError, match="Data leakage"):
        validate_feature_list(["population", "btk_fixed_subs"])
    with pytest.raises(ValueError, match="Data leakage"):
        validate_feature_list(["population", "fixed_download_kbps"])
    with pytest.raises(ValueError, match="Data leakage"):
        validate_feature_list(["population", "mobile_download_kbps"], target="mobile")
    # Cross-network mobile co-measurement is valid when predicting fixed broadband
    assert validate_feature_list(["population", "mobile_download_kbps"], target="fixed") == [
        "population", "mobile_download_kbps",
    ]
    with pytest.raises(ValueError, match="duplicate"):
        validate_feature_list(["population", "population"])
    with pytest.raises(ValueError, match="empty"):
        validate_feature_list([])


def test_manifest_and_booster_roundtrip_on_non_ascii_path(tmp_path: Path):
    non_ascii = tmp_path / "Türkiye_modeller"
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"population": rng.uniform(1, 1000, 50), "dist_lte_km": rng.uniform(0, 20, 50)})
    y = pd.Series(10.0 - 0.1 * X["dist_lte_km"])
    m = fit(X, y, {"n_estimators": 10, "num_leaves": 7, "min_child_samples": 5, "random_state": 0})

    bpath = save_booster(m, non_ascii / "lgbm_fixed_reg.txt")
    loaded = load_booster(bpath)
    np.testing.assert_allclose(loaded.predict(X), m.predict(X), rtol=1e-5)

    mf = ArtifactManifest(
        features=["population", "dist_lte_km"],
        model_files={"reg_mean": "lgbm_fixed_reg.txt"},
        decision_threshold=0.65,
        metrics_summary={"r2_log": 0.9},
    )
    mpath = save_manifest(mf, non_ascii / "manifest.json")
    mf2 = load_manifest(mpath)
    assert mf2.features == ["population", "dist_lte_km"]
    assert mf2.decision_threshold == 0.65
