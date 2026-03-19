from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

from src.data import load_raw_data
from src.utils import save_json, set_seed


@dataclass
class BaselineConfig:
    train_data_path: str
    dev_data_path: str
    output_dir: str
    n_splits: int = 5
    seed: int = 42
    method: str = "mean"


@dataclass
class BaselineResult:
    metrics_path: str
    train_predictions_path: str
    dev_predictions_path: str
    method: str
    train_rmse: float
    dev_rmse: float


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        corr, _ = pearsonr(y_true, y_pred)
        corr = float(cast(float, corr))
        if np.isnan(corr):
            return 0.0
        return corr
    except Exception:
        return 0.0


def _fit_fold_baseline(y_train, method):
    if method == "mean":
        return float(np.mean(y_train))

    raise ValueError(f"Unsupported baseline method: {method}")


def _predict_with_baseline(model_value, size):
    return np.full(size, model_value, dtype=float)


def run_baseline_pipeline(config: BaselineConfig) -> BaselineResult:
    set_seed(config.seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_frame = load_raw_data(config.train_data_path)
    dev_frame = load_raw_data(config.dev_data_path)

    y_train = train_frame["score"].to_numpy(dtype=float)
    y_dev = dev_frame["score"].to_numpy(dtype=float)

    splitter = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.seed)
    oof_predictions = np.zeros(len(train_frame), dtype=float)
    fold_rmse = []

    for train_idx, valid_idx in splitter.split(train_frame):
        baseline_value = _fit_fold_baseline(y_train[train_idx], config.method)
        fold_predictions = _predict_with_baseline(baseline_value, len(valid_idx))
        oof_predictions[valid_idx] = fold_predictions
        fold_rmse.append(root_mean_squared_error(y_train[valid_idx], fold_predictions))

    full_baseline_value = _fit_fold_baseline(y_train, config.method)
    dev_predictions = _predict_with_baseline(full_baseline_value, len(dev_frame))

    train_predictions_path = output_dir / "train_oof_predictions.csv"
    dev_predictions_path = output_dir / "dev_predictions.csv"
    metrics_path = output_dir / "baseline_metrics.json"

    pd.DataFrame({"prediction": oof_predictions}).to_csv(train_predictions_path, index=False)
    pd.DataFrame({"prediction": dev_predictions}).to_csv(dev_predictions_path, index=False)

    metrics = {
        "config": asdict(config),
        "method": config.method,
        "fold_rmse": [float(score) for score in fold_rmse],
        "train_rmse": float(root_mean_squared_error(y_train, oof_predictions)),
        "train_pearson": _safe_pearson(y_train, oof_predictions),
        "dev_rmse": float(root_mean_squared_error(y_dev, dev_predictions)),
        "dev_pearson": _safe_pearson(y_dev, dev_predictions),
        "constant_prediction": float(full_baseline_value),
    }
    save_json(metrics, metrics_path)

    return BaselineResult(
        metrics_path=str(metrics_path),
        train_predictions_path=str(train_predictions_path),
        dev_predictions_path=str(dev_predictions_path),
        method=config.method,
        train_rmse=float(metrics["train_rmse"]),
        dev_rmse=float(metrics["dev_rmse"]),
    )
