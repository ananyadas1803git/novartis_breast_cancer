"""Stage 06: Final Serialized Pipeline Inference & Submission Verification.

Converts notebooks/07_kaggle_submit.ipynb into a reproducible Python script.
Loads artifacts/models/final_survival_model.joblib, scores the 6 unseen test
patients, plots survival curves, and validates artifacts/submissions/submission.csv
against data/raw/sample_submission.csv.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.features import load_test_features, load_training_dataset


def predict_bundle(bundle: dict, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Generate final risk scores and survival curves from serialized bundle."""
    time_grid = bundle["time_grid"]
    if bundle["is_ensemble"]:
        risk_total = np.zeros(len(X_df), dtype=float)
        surv_list = []
        for m in bundle["members"]:
            comp = bundle["components"][m]
            Xp = comp["preprocessor"].transform(X_df)
            mdl = comp["model"]
            fam = comp["config"]["family"]
            if fam == "CoxPH":
                r_raw = mdl.predict_log_partial_hazard(Xp).to_numpy(dtype=float)
                s_mat = np.clip(mdl.predict_survival_function(Xp, times=time_grid).to_numpy().T, 0.0, 1.0)
            elif fam == "CoxNet":
                a = float(comp["config"]["alpha"])
                r_raw = mdl.predict(Xp, alpha=a).astype(float)
                fns = mdl.predict_survival_function(Xp, alpha=a, return_array=False)
                s_mat = np.array([np.clip(fn(np.clip(time_grid, fn.domain[0], fn.domain[1])), 0.0, 1.0) for fn in fns])
            else:
                r_raw = mdl.predict(Xp).astype(float)
                fns = mdl.predict_survival_function(Xp, return_array=False)
                s_mat = np.array([np.clip(fn(np.clip(time_grid, fn.domain[0], fn.domain[1])), 0.0, 1.0) for fn in fns])

            if bundle["method"] == "zscore":
                sd = comp["train_score_std"]
                r_scaled = (r_raw - comp["train_score_mean"]) / (sd if sd > 1e-12 else 1.0)
            else:
                ref = comp["train_scores_ref"]
                r_scaled = np.array([float(np.mean(ref <= v)) for v in r_raw])
            risk_total += r_scaled
            surv_list.append(s_mat)
        return risk_total / len(bundle["members"]), np.mean(surv_list, axis=0)

    Xp = bundle["preprocessor"].transform(X_df)
    mdl = bundle["model"]
    fam = bundle["config"]["family"]
    if fam == "CoxPH":
        return mdl.predict_log_partial_hazard(Xp).to_numpy(dtype=float), np.clip(
            mdl.predict_survival_function(Xp, times=time_grid).to_numpy().T, 0.0, 1.0
        )
    if fam == "CoxNet":
        a = float(bundle["config"]["alpha"])
        fns = mdl.predict_survival_function(Xp, alpha=a, return_array=False)
        return mdl.predict(Xp, alpha=a).astype(float), np.array(
            [np.clip(fn(np.clip(time_grid, fn.domain[0], fn.domain[1])), 0.0, 1.0) for fn in fns]
        )
    fns = mdl.predict_survival_function(Xp, return_array=False)
    return mdl.predict(Xp).astype(float), np.array(
        [np.clip(fn(np.clip(time_grid, fn.domain[0], fn.domain[1])), 0.0, 1.0) for fn in fns]
    )


def main() -> None:
    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150})

    cfg = load_config(ROOT)
    ds = load_training_dataset(cfg)
    X_test, test_ids, test_st = load_test_features(cfg, expected_columns=list(ds.X_train.columns))
    sample_sub = pd.read_csv(cfg.path("sample_submission"))

    model_path = cfg.path("models_dir") / "final_survival_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing {model_path}. Run scripts/run_experiment.py first.")
    bundle = joblib.load(model_path)

    test_risk, test_surv = predict_bundle(bundle, X_test)
    sub_df = pd.DataFrame({cfg.id_col: test_ids, "prediction": test_risk})

    # Strict validation against sample_submission.csv
    assert list(sub_df.columns) == list(sample_sub.columns), "Column mismatch!"
    assert len(sub_df) == len(sample_sub) == 6, "Row count mismatch!"
    assert (sub_df[cfg.id_col].values == sample_sub[cfg.id_col].values).all(), "USUBJID order mismatch!"
    assert sub_df["prediction"].notna().all() and np.isfinite(sub_df["prediction"]).all(), "Invalid predictions!"
    assert sub_df["prediction"].nunique() > 1, "Constant predictions!"

    sub_path = cfg.path("final_submission")
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(sub_path, index=False)

    # Save survival curve plot for the 6 test patients
    time_grid = bundle["time_grid"]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    pal = sns.color_palette("tab10", n_colors=len(X_test))
    for i in range(len(X_test)):
        st = int(test_st.iloc[i])
        ls = "-" if st == 2 else "--"
        ax.plot(time_grid, test_surv[i, :], linestyle=ls, linewidth=2.2, color=pal[i], label=f"{test_ids.iloc[i][:8]}… (ST={st}, risk={test_risk[i]:+.2f})")
    ax.set_xlabel("Days After Day-99 Landmark")
    ax.set_ylabel("Predicted Progression-Free Probability S(t|x)")
    ax.set_ylim(0, 1.03)
    ax.set_title(f"Predicted Survival Curves — 6 Test Patients ({bundle['selected_model_name']})")
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    fig_path = cfg.path("figures_dir") / "final_test_survival_curves.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[ALL CHECKS PASSED] Saved final submission to: {sub_path}")
    print(sub_df.to_string(index=False))
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
