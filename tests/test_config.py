from pathlib import Path

from gapmap.config import REPO_ROOT, load_config


def test_load_default_config_resolves_paths():
    cfg = load_config()
    assert cfg["project"]["country_iso3"] == "TUR"
    assert cfg["grid"]["analysis_resolution"] == 9
    assert cfg["grid"]["siting_resolution"] == 9
    assert "overview_resolution" not in cfg["grid"]
    assert "micro_resolution" not in cfg["grid"]
    assert cfg["siting"]["coverage_k"] == 0
    assert cfg["siting"]["min_separation_k"] == 5
    assert cfg["siting"]["budget_sites"] == 100
    assert "population_k1" not in cfg["model"]["features"]
    assert "population_k2" not in cfg["model"]["features"]
    assert "schools_count" in cfg["model"]["features"]
    assert "public_institutions_count" in cfg["model"]["features"]
    assert "commercial_hubs_count" in cfg["model"]["features"]
    assert "mean_building_area_m2" in cfg["model"]["features"]
    assert "pop_per_building" in cfg["model"]["features"]
    assert "dist_power_line_km" in cfg["model"]["features"]
    assert "dist_ixp_km" in cfg["model"]["features"]
    assert "viirs_ntl_mean_2km" in cfg["model"]["features"]
    assert "mobile_upload_ratio" in cfg["model"]["features"]
    assert "rwi_score" in cfg["model"]["features"]
    assert "ghsl_height_mean_m" in cfg["model"]["features"]
    assert "built_volume_m3" in cfg["model"]["features"]
    assert cfg["model"]["use_8q_training_panel"] is True
    assert cfg["model"]["empirical_bayes_weighting"] is True
    assert cfg["model"]["ensemble_stacking"] is True
    assert cfg["model"]["cross_target_chaining"] is True
    assert cfg["model"]["satclip_pca_components"] == 12
    assert cfg["model"]["spatial_gnn_enabled"] is True
    assert cfg["labels"]["underserved_kbps"] == 10000
    assert cfg["paths"]["processed"] == REPO_ROOT / "data" / "processed"
    assert cfg["paths"]["models"] == REPO_ROOT / "models"


def test_load_config_custom_path_and_env_overrides(tmp_path: Path, monkeypatch):
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "project:\n  name: Custom\npaths:\n  raw: raw\n  interim: interim\n  processed: processed\n"
        "  external: external\n  boundary: external/turkey_adm0.geojson\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "custom_data"
    models_dir = tmp_path / "custom_models"
    monkeypatch.setenv("GAPMAP_DATA_DIR", str(data_dir))
    monkeypatch.setenv("GAPMAP_MODELS_DIR", str(models_dir))

    cfg = load_config(custom_yaml)
    assert cfg["project"]["name"] == "Custom"
    assert cfg["paths"]["processed"] == data_dir / "processed"
    assert cfg["paths"]["boundary"] == data_dir / "external" / "turkey_adm0.geojson"
    assert cfg["paths"]["models"] == models_dir
