import numpy as np
import pandas as pd

from gapmap.labels import assign_serving_status, label_hexes


def test_labels_and_boundary_conditions():
    df = pd.DataFrame({
        "h3": ["a", "b", "c", "d", "e"],
        "download_kbps": [5000.0, 10000.0, 3000.0, 9999.9, np.nan],
        "tests": [10, 5, 2, 5, 20],
    })
    out = label_hexes(df, 10_000, 5)
    assert out["status"].tolist() == ["underserved", "served", "unmeasured", "underserved", "unmeasured"]
    assert out["underserved"].isna().tolist() == [False, False, True, False, True]
    assert int(out.loc[0, "underserved"]) == 1
    assert int(out.loc[1, "underserved"]) == 0


def test_assign_serving_status_strict_speed_consistent_default():
    pop = pd.Series([0.0, 500.0, 500.0, 500.0, 500.0, 500.0])
    spd = np.array([2000.0, 5000.0, 30000.0, 16200.0, 8500.0, 20000.0])
    prob = np.array([0.9, 0.1, 0.9, 0.8, 0.1, 0.2])
    measured = np.array([False, True, True, False, False, False])
    # Default: strictly speed-consistent (<10 Mb/s); 16.2 Mb/s unmeasured block stays served!
    st = assign_serving_status(
        pop, spd, threshold_kbps=10_000, underserved_prob=prob, prob_threshold=0.3, measured=measured
    )
    assert st.tolist() == ["uninhabited", "underserved", "served", "served", "underserved", "served"]

    # Explicit opt-in override still works if requested intentionally
    st_ov = assign_serving_status(
        pop, spd, threshold_kbps=10_000, underserved_prob=prob,
        prob_threshold=0.6, measured=measured, allow_prob_override=True,
    )
    assert st_ov.tolist() == ["uninhabited", "underserved", "served", "underserved", "underserved", "served"]

    # Improvement mask only promotes served blocks (>=10 Mb/s), never alters underserved or uninhabited
    imp_mask = np.array([True, True, False, True, True, False])
    st_imp = assign_serving_status(pop, spd, threshold_kbps=10_000, measured=measured, improvement_mask=imp_mask)
    assert st_imp.tolist() == ["uninhabited", "underserved", "served", "improvement", "underserved", "served"]
