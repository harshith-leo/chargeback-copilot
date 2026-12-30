"""Train, compare, calibrate, and save dispute win-probability models.

Usage:
    python -m ml.train --db-path data/chargeback.db
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from core.config import get_settings
from core.db import get_connection
from ml.features import FEATURE_COLUMNS, dataframe_from_historical

DEFAULT_ARTIFACTS_DIR = Path("ml/artifacts")
DEFAULT_COMPARISON_JSON = Path("ml/comparison_table.json")
DEFAULT_COMPARISON_MD = Path("ml/comparison_table.md")


def _load_historical_rows(db_path: str | Path) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM historical_cases ORDER BY opened_at ASC, case_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _measure_latency_ms(
    model: Any,
    X_sample: np.ndarray,
    repeats: int = 5,
    single_repeats: int = 20,
) -> tuple[float, float]:
    """Return (avg_batch_ms, avg_single_row_ms)."""
    t0 = time.perf_counter()
    for _ in range(repeats):
        model.predict_proba(X_sample)
    batch_ms = ((time.perf_counter() - t0) / repeats) * 1000.0

    one = X_sample[:1]
    n_single = min(single_repeats, max(1, len(X_sample)))
    t1 = time.perf_counter()
    for _ in range(n_single):
        model.predict_proba(one)
    single_ms = ((time.perf_counter() - t1) / n_single) * 1000.0
    return batch_ms, single_ms


def _eval_split(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    latency_repeats: int = 5,
    single_repeats: int = 20,
) -> dict[str, float]:
    probs = model.predict_proba(X)[:, 1]
    pr_auc = float(average_precision_score(y, probs))
    brier = float(brier_score_loss(y, probs))
    batch_ms, single_ms = _measure_latency_ms(
        model, X, repeats=latency_repeats, single_repeats=single_repeats
    )
    return {
        "pr_auc": round(pr_auc, 4),
        "brier": round(brier, 4),
        "batch_latency_ms": round(batch_ms, 2),
        "single_latency_ms": round(single_ms, 3),
    }


def _build_candidates(seed: int = 42) -> list[tuple[str, Any]]:
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    return [("logistic_regression", logreg), ("xgboost", xgb)]


def _maybe_run_tabpfn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    tabpfn_token: str,
    seed: int = 42,
) -> tuple[dict[str, Any], Any | None]:
    if not tabpfn_token:
        return (
            {
                "model": "tabpfn",
                "status": "skipped (TABPFN_TOKEN unset)",
                "calibrated": False,
                "val_pr_auc": None,
                "val_brier": None,
                "val_batch_latency_ms": None,
                "val_single_latency_ms": None,
            },
            None,
        )
    try:
        os.environ.setdefault("TABPFN_TOKEN", tabpfn_token)
        from tabpfn import TabPFNClassifier  # type: ignore[import-not-found]

        clf = TabPFNClassifier(
            device="cpu",
            n_estimators=4,
            fit_mode="fit_with_cache",
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        metrics = _eval_split(clf, X_val, y_val, latency_repeats=1, single_repeats=3)
        return (
            {
                "model": "tabpfn",
                "status": "evaluated",
                "calibrated": False,
                "val_pr_auc": metrics["pr_auc"],
                "val_brier": metrics["brier"],
                "val_batch_latency_ms": metrics["batch_latency_ms"],
                "val_single_latency_ms": metrics["single_latency_ms"],
            },
            clf,
        )
    except Exception as exc:
        return (
            {
                "model": "tabpfn",
                "status": f"skipped ({type(exc).__name__}: {exc})",
                "calibrated": False,
                "val_pr_auc": None,
                "val_brier": None,
                "val_batch_latency_ms": None,
                "val_single_latency_ms": None,
            },
            None,
        )


def _maybe_run_tabicl(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    enabled: bool = False,
    model_path: str = "",
    allow_auto_download: bool = False,
    seed: int = 42,
) -> tuple[dict[str, Any], Any | None]:
    if not enabled:
        return (
            {
                "model": "tabiclv2",
                "status": "skipped (offline/disabled)",
                "calibrated": False,
                "val_pr_auc": None,
                "val_brier": None,
                "val_batch_latency_ms": None,
                "val_single_latency_ms": None,
            },
            None,
        )
    if model_path:
        ckpt_path = Path(model_path)
        if not ckpt_path.exists():
            return (
                {
                    "model": "tabiclv2",
                    "status": f"skipped (checkpoint not found: {ckpt_path})",
                    "calibrated": False,
                    "val_pr_auc": None,
                    "val_brier": None,
                    "val_batch_latency_ms": None,
                    "val_single_latency_ms": None,
                },
                None,
            )
    elif not allow_auto_download:
        return (
            {
                "model": "tabiclv2",
                "status": "skipped (TABICL_MODEL_PATH unset)",
                "calibrated": False,
                "val_pr_auc": None,
                "val_brier": None,
                "val_batch_latency_ms": None,
                "val_single_latency_ms": None,
            },
            None,
        )
    try:
        from tabicl import TabICLClassifier  # type: ignore[import-not-found]

        clf = TabICLClassifier(
            checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
            model_path=model_path or None,
            device="cpu",
            kv_cache=True,
            allow_auto_download=allow_auto_download,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        metrics = _eval_split(clf, X_val, y_val, latency_repeats=1, single_repeats=3)
        return (
            {
                "model": "tabiclv2",
                "status": "evaluated",
                "calibrated": False,
                "val_pr_auc": metrics["pr_auc"],
                "val_brier": metrics["brier"],
                "val_batch_latency_ms": metrics["batch_latency_ms"],
                "val_single_latency_ms": metrics["single_latency_ms"],
            },
            clf,
        )
    except Exception as exc:
        return (
            {
                "model": "tabiclv2",
                "status": f"skipped ({type(exc).__name__}: {exc})",
                "calibrated": False,
                "val_pr_auc": None,
                "val_brier": None,
                "val_batch_latency_ms": None,
                "val_single_latency_ms": None,
            },
            None,
        )


def _render_markdown(report: dict[str, Any]) -> str:
    test_metrics = report.get("test_metrics")
    if test_metrics is not None:
        test_line = (
            f"- **Test set report (evaluated once for chosen model)**: PR-AUC=`{test_metrics['pr_auc']:.4f}`, "
            f"Brier=`{test_metrics['brier']:.4f}`, single-row latency=`{test_metrics['single_latency_ms']:.3f} ms`"
        )
    else:
        test_line = "- **Test set report**: Not evaluated (validation-only run)"
    lines = [
        "# ML Model Comparison Table (Synthetic Demo Estimate)",
        "",
        f"- **Splits (chronological)**: train={report['splits']['train']}, val={report['splits']['val']}, test={report['splits']['test']}",
        f"- **Selected model (by validation PR-AUC, Brier tie-break)**: `{report['chosen_model']}` (calibrated={report['chosen_calibrated']})",
        test_line,
        "",
        "| Model | Status | Calibrated | Val PR-AUC | Val Brier | Val Batch Latency (ms) | Val Single Latency (ms) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["comparison"]:
        pr = f"{row['val_pr_auc']:.4f}" if row["val_pr_auc"] is not None else "N/A"
        br = f"{row['val_brier']:.4f}" if row["val_brier"] is not None else "N/A"
        bl = f"{row['val_batch_latency_ms']:.2f}" if row["val_batch_latency_ms"] is not None else "N/A"
        sl = f"{row['val_single_latency_ms']:.3f}" if row["val_single_latency_ms"] is not None else "N/A"
        lines.append(f"| `{row['model']}` | {row['status']} | {row['calibrated']} | {pr} | {br} | {bl} | {sl} |")
    lines.append("")
    lines.append("> Note: All scores are computed on synthetic historical cases and labeled `synthetic demo estimate`.")
    return "\n".join(lines) + "\n"


def train_and_evaluate(
    db_path: str | Path,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    comparison_json_path: str | Path = DEFAULT_COMPARISON_JSON,
    comparison_md_path: str | Path = DEFAULT_COMPARISON_MD,
    tabpfn_token: str | None = None,
    run_tabicl: bool = False,
    tabicl_model_path: str | None = None,
    allow_tabicl_download: bool = False,
    evaluate_test: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train candidates on chronological train/val/test splits, pick on val, optionally report test once."""
    rows = _load_historical_rows(db_path)
    if len(rows) < 50:
        raise ValueError(f"Expected at least 50 historical_cases rows, found {len(rows)}.")

    df = dataframe_from_historical(rows)
    X_all = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_all = df["outcome"].to_numpy(dtype=np.int64)

    n = len(df)
    n_train = int(n * 0.60)
    n_val = int(n * 0.20)
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val, y_val = X_all[n_train : n_train + n_val], y_all[n_train : n_train + n_val]
    X_test, y_test = X_all[n_train + n_val :], y_all[n_train + n_val :]

    comparison: list[dict[str, Any]] = []
    fitted_models: dict[str, tuple[Any, bool]] = {}
    xgb_raw_model: Any | None = None

    for name, estimator in _build_candidates(seed=seed):
        estimator.fit(X_train, y_train)
        raw_val = _eval_split(estimator, X_val, y_val)

        if name == "xgboost":
            xgb_raw_model = estimator

        # Check whether 5-fold sigmoid calibration on train improves validation Brier score
        cal_clf = CalibratedClassifierCV(
            estimator=_build_candidates(seed=seed)[0 if name == "logistic_regression" else 1][1],
            method="sigmoid",
            cv=5,
        )
        cal_clf.fit(X_train, y_train)
        cal_val = _eval_split(cal_clf, X_val, y_val)

        use_cal = cal_val["brier"] < raw_val["brier"] - 0.002
        chosen_est = cal_clf if use_cal else estimator
        chosen_val = cal_val if use_cal else raw_val

        comparison.append(
            {
                "model": name,
                "status": "evaluated",
                "calibrated": use_cal,
                "val_pr_auc": chosen_val["pr_auc"],
                "val_brier": chosen_val["brier"],
                "raw_val_brier": raw_val["brier"],
                "cal_val_brier": cal_val["brier"],
                "val_batch_latency_ms": chosen_val["batch_latency_ms"],
                "val_single_latency_ms": chosen_val["single_latency_ms"],
            }
        )
        fitted_models[name] = (chosen_est, use_cal)

    token = tabpfn_token if tabpfn_token is not None else get_settings().tabpfn_token
    tabpfn_row, tabpfn_model = _maybe_run_tabpfn(X_train, y_train, X_val, y_val, token, seed=seed)
    comparison.append(tabpfn_row)
    if tabpfn_model is not None:
        fitted_models["tabpfn"] = (tabpfn_model, False)

    ic_model_path = tabicl_model_path if tabicl_model_path is not None else get_settings().tabicl_model_path
    tabicl_row, tabicl_model = _maybe_run_tabicl(
        X_train,
        y_train,
        X_val,
        y_val,
        enabled=run_tabicl,
        model_path=ic_model_path,
        allow_auto_download=allow_tabicl_download,
        seed=seed,
    )
    comparison.append(tabicl_row)
    if tabicl_model is not None:
        fitted_models["tabiclv2"] = (tabicl_model, False)

    # Select winner strictly on validation split: highest PR-AUC, then lowest Brier
    evaluated = [r for r in comparison if r["status"] == "evaluated"]
    winner_row = max(evaluated, key=lambda r: (r["val_pr_auc"], -r["val_brier"]))
    chosen_name = winner_row["model"]
    chosen_model, chosen_calibrated = fitted_models[chosen_name]

    # Report test metrics ONCE for the chosen model only (skipped when evaluate_test=False)
    test_metrics: dict[str, float] | None = None
    if evaluate_test:
        is_icl = chosen_name in {"tabpfn", "tabiclv2"}
        test_metrics = _eval_split(
            chosen_model,
            X_test,
            y_test,
            latency_repeats=1 if is_icl else 5,
            single_repeats=3 if is_icl else 20,
        )

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "chosen_model.joblib"
    xgb_path = out_dir / "xgb_shap_model.joblib"
    meta_path = out_dir / "model_meta.json"

    joblib.dump(chosen_model, model_path)
    if xgb_raw_model is not None:
        joblib.dump(xgb_raw_model, xgb_path)

    report: dict[str, Any] = {
        "label": "synthetic demo estimate",
        "feature_columns": FEATURE_COLUMNS,
        "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "chosen_model": chosen_name,
        "chosen_calibrated": chosen_calibrated,
        "comparison": comparison,
        "test_metrics": test_metrics,
        "artifacts": {
            "chosen_model": str(model_path),
            "xgb_shap_model": str(xgb_path),
            "meta": str(meta_path),
        },
    }

    meta_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(comparison_json_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(comparison_md_path).write_text(_render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train and compare ML models for dispute win probability.")
    parser.add_argument("--db-path", default=str(settings.db_path), help="SQLite database path.")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR), help="Directory for model artifacts.")
    parser.add_argument("--run-tabicl", action="store_true", help="Include TabICLv2 in the model comparison.")
    parser.add_argument(
        "--tabicl-model-path",
        default=None,
        help="Optional local path to TabICLv2 checkpoint (defaults to TABICL_MODEL_PATH env var).",
    )
    parser.add_argument(
        "--allow-tabicl-download",
        action="store_true",
        help="Allow downloading the TabICLv2 checkpoint from Hugging Face Hub if not cached locally.",
    )
    parser.add_argument("--skip-test", action="store_true", help="Skip test set evaluation (validation-only run).")
    args = parser.parse_args()

    report = train_and_evaluate(
        args.db_path,
        artifacts_dir=args.artifacts_dir,
        run_tabicl=args.run_tabicl,
        tabicl_model_path=args.tabicl_model_path,
        allow_tabicl_download=args.allow_tabicl_download,
        evaluate_test=not args.skip_test,
    )
    print(_render_markdown(report))


if __name__ == "__main__":
    main()
