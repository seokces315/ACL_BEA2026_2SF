from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

from src.calibration.features2 import ClosedTrackFeatureExtractorV5
from src.calibration.models import (
    build_regressor,
    ensure_model_dependencies,
    normalize_model_names,
    optimize_blend,
)
from src.data import attach_prediction_column, load_raw_data
from src.utils import save_json, set_seed


@dataclass
class CalibrationConfig:
    train_data_path: str
    dev_data_path: str
    output_dir: str
    train_pred_path: Optional[str] = None
    dev_pred_path: Optional[str] = None
    train_pred_column: str = "prediction"
    dev_pred_column: str = "prediction"
    feature_set: str = "all"
    top_k_features: int = 40
    models: tuple[str, ...] = ("lightgbm", "xgboost")
    n_splits: int = 5
    seed: int = 42


@dataclass
class CalibrationResult:
    metrics_path: str
    train_predictions_path: str
    dev_predictions_path: str
    feature_columns_path: str
    best_oof_model: str
    best_oof_rmse: float
    baseline_dev_rmse: float
    best_dev_rmse: float


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        corr, _ = pearsonr(y_true, y_pred)
        corr = float(cast(float, corr))
        if np.isnan(corr):
            return 0.0
        return float(corr)
    except Exception:
        return 0.0


def _build_stage2_matrix(feature_frame: pd.DataFrame, base_prediction: pd.Series) -> pd.DataFrame:
    matrix = feature_frame.copy()
    matrix["base_prediction"] = base_prediction.astype(float).to_numpy()
    matrix["base_prediction_sq"] = np.square(matrix["base_prediction"])
    matrix["base_prediction_abs"] = np.abs(matrix["base_prediction"])

    # Expand feature space: generate interactions with base_prediction for all extracted features
    numeric_cols = matrix.select_dtypes(include=[np.number]).columns
    for column in numeric_cols:
        # In features2.py features are not prefixed with fx_ but we still want interactions 
        # for float/int features. Skip id, object, and derived prediction columns.
        if column not in ["base_prediction", "base_prediction_sq", "base_prediction_abs"] and not str(column).endswith("_pred"):
            suffix = str(column).lower()
            matrix[f"base_x_{suffix}"] = matrix["base_prediction"] * matrix[column]

    numeric_matrix = matrix.apply(pd.to_numeric, errors="coerce")
    return numeric_matrix


def _finalize_matrices(
    train_matrix: pd.DataFrame,
    dev_matrix: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_matrix = train_matrix.replace([np.inf, -np.inf], np.nan)
    dev_matrix = dev_matrix.replace([np.inf, -np.inf], np.nan)

    medians = train_matrix.median(numeric_only=True)
    train_matrix = train_matrix.fillna(medians).fillna(0.0)
    
    # Preserve fold prediction columns in dev_matrix if they exist
    fold_cols = [col for col in dev_matrix.columns if str(col).startswith("fold") and str(col).endswith("_pred")]
    target_cols = list(train_matrix.columns)
    for col in fold_cols:
        if col not in target_cols:
            target_cols.append(col)
            
    dev_matrix = dev_matrix.reindex(columns=target_cols).fillna(medians).fillna(0.0)

    return train_matrix, dev_matrix


def _clip_predictions(predictions: Any, lower: float, upper: float) -> np.ndarray:
    return np.clip(np.asarray(predictions, dtype=float), lower, upper)


def _apply_clipped_blend(
    base_prediction: np.ndarray,
    candidate_prediction: np.ndarray,
    clip_threshold: float = 2.0,
) -> np.ndarray:
    blended = candidate_prediction.copy()
    mask = base_prediction > clip_threshold
    blended[mask] = base_prediction[mask]
    return blended


def _apply_middle_only_isotonic(
    predictions: np.ndarray,
    calibrator: IsotonicRegression,
    lower: float = -2.5,
    upper: float = 2.5,
) -> np.ndarray:
    calibrated = predictions.copy()
    mask = (predictions >= lower) & (predictions <= upper)
    if mask.any():
        calibrated[mask] = calibrator.predict(predictions[mask])
    return calibrated


def _tail_calibration(
    predictions: np.ndarray,
    ref_std: float,
    ref_mean: float,
    max_scale: float = 1.05,
) -> np.ndarray:
    pred_std = float(np.std(predictions))
    if pred_std < 1e-8:
        return predictions.copy()

    scale = np.clip(ref_std / pred_std, 1.0 / max_scale, max_scale)
    centered = predictions - float(np.mean(predictions))
    return (centered * scale) + ref_mean


def _run_oof_gated_postprocessing(
    train_prediction: np.ndarray,
    dev_prediction: np.ndarray,
    base_train: np.ndarray,
    base_dev: np.ndarray,
    y_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    current_train = train_prediction.copy()
    current_dev = dev_prediction.copy()
    current_rmse = float(root_mean_squared_error(y_train, current_train))
    decisions: Dict[str, Any] = {
        "initial_oof_rmse": current_rmse,
        "clip_threshold": 2.0,
        "isotonic_range": [-2.5, 2.5],
        "tail_max_scale": 1.05,
        "applied": [],
    }

    clipped_train = _apply_clipped_blend(base_train, current_train, clip_threshold=2.0)
    clipped_dev = _apply_clipped_blend(base_dev, current_dev, clip_threshold=2.0)
    clipped_rmse = float(root_mean_squared_error(y_train, clipped_train))
    decisions["clipped_oof_rmse"] = clipped_rmse
    if clipped_rmse < current_rmse:
        current_train = clipped_train
        current_dev = clipped_dev
        current_rmse = clipped_rmse
        decisions["applied"].append("clipped_blend")

    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(current_train, y_train)
    iso_train = _apply_middle_only_isotonic(current_train, isotonic, lower=-2.5, upper=2.5)
    iso_dev = _apply_middle_only_isotonic(current_dev, isotonic, lower=-2.5, upper=2.5)
    iso_rmse = float(root_mean_squared_error(y_train, iso_train))
    decisions["isotonic_oof_rmse"] = iso_rmse
    if iso_rmse < current_rmse:
        current_train = iso_train
        current_dev = iso_dev
        current_rmse = iso_rmse
        decisions["applied"].append("middle_only_isotonic")

    tail_train = _tail_calibration(
        current_train,
        ref_std=float(np.std(y_train)),
        ref_mean=float(np.mean(y_train)),
        max_scale=1.05,
    )
    tail_dev = _tail_calibration(
        current_dev,
        ref_std=float(np.std(y_train)),
        ref_mean=float(np.mean(y_train)),
        max_scale=1.05,
    )
    tail_rmse = float(root_mean_squared_error(y_train, tail_train))
    decisions["tail_oof_rmse"] = tail_rmse
    if tail_rmse < current_rmse:
        current_train = tail_train
        current_dev = tail_dev
        current_rmse = tail_rmse
        decisions["applied"].append("tail_calibration")

    decisions["final_oof_rmse"] = current_rmse
    return current_train, current_dev, decisions


def _run_single_experiment(
    model_name: str,
    target_mode: str,
    train_matrix: pd.DataFrame,
    dev_matrix: pd.DataFrame,
    y_train: np.ndarray,
    y_dev: np.ndarray,
    base_train: np.ndarray,
    base_dev: np.ndarray,
    n_splits: int,
    seed: int,
) -> Dict[str, object]:
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_predictions = np.zeros(len(train_matrix), dtype=float)
    dev_predictions = np.zeros(len(dev_matrix), dtype=float)
    fold_rmse: List[float] = []
    lower = float(y_train.min() - 0.25)
    upper = float(y_train.max() + 0.25)

    # Use only features that are present in train_matrix for prediction
    X_dev_features = dev_matrix[train_matrix.columns]

    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(train_matrix)):
        fold_seed = seed + fold_idx
        model = build_regressor(model_name, seed=fold_seed)

        X_train_fold = train_matrix.iloc[train_idx]
        X_valid_fold = train_matrix.iloc[valid_idx]
        y_train_fold = y_train[train_idx]

        # Stage 1 fold-aligned base predictions
        base_train_fold = base_train[train_idx]
        base_valid_fold = base_train[valid_idx]
        base_dev_fold_specific = dev_matrix[f"fold{fold_idx}_pred"].to_numpy()

        if target_mode == "residual":
            fit_target = y_train_fold - base_train_fold
        else:
            fit_target = y_train_fold

        model.fit(X_train_fold, fit_target)
        fold_pred = model.predict(X_valid_fold)
        dev_fold_pred = model.predict(X_dev_features)

        if target_mode == "residual":
            fold_pred = fold_pred + base_valid_fold
            dev_fold_pred = dev_fold_pred + base_dev_fold_specific

        fold_pred = _clip_predictions(fold_pred, lower=lower, upper=upper)
        dev_fold_pred = _clip_predictions(dev_fold_pred, lower=lower, upper=upper)

        oof_predictions[valid_idx] = fold_pred
        dev_predictions += dev_fold_pred / n_splits
        fold_rmse.append(root_mean_squared_error(y_train[valid_idx], fold_pred))

    return {
        "model_name": model_name,
        "target_mode": target_mode,
        "oof_prediction": oof_predictions,
        "dev_prediction": dev_predictions,
        "fold_rmse": [float(score) for score in fold_rmse],
        "oof_rmse": float(root_mean_squared_error(y_train, oof_predictions)),
        "oof_pearson": _safe_pearson(y_train, oof_predictions),
        "dev_rmse": float(root_mean_squared_error(y_dev, dev_predictions)),
        "dev_pearson": _safe_pearson(y_dev, dev_predictions),
    }


def _select_best_model(model_results: Dict[str, Dict[str, Any]]) -> tuple[str, Dict[str, Any]]:
    best_name = min(
        model_results,
        key=lambda name: float(cast(float, model_results[name]["oof_rmse"])),
    )
    return best_name, model_results[best_name]


def _save_prediction_frame(
    frame: pd.DataFrame,
    path: Path,
    score_column: str,
    prediction_columns: Dict[str, np.ndarray],
) -> None:
    export_columns = [
        col
        for col in [
            "en_target_word",
            "en_target_pos",
            "en_target_clue",
            "L1_source_word",
            "L1_context",
            "score",
            score_column,
            "base_prediction",
        ]
        if col in frame.columns
    ]

    export_frame = frame[export_columns].copy()
    for column_name, values in prediction_columns.items():
        export_frame[column_name] = values

    export_frame.to_csv(path, index=False)


def run_calibration_pipeline(config: CalibrationConfig) -> CalibrationResult:
    set_seed(config.seed)

    model_names = normalize_model_names(config.models)
    ensure_model_dependencies(model_names)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_frame = load_raw_data(config.train_data_path)
    dev_frame = load_raw_data(config.dev_data_path)

    # Attach OOF predictions for train
    train_frame = attach_prediction_column(
        train_frame,
        pred_path=config.train_pred_path,
        pred_column=config.train_pred_column,
        output_column="base_prediction",
    )

    # Attach all fold-specific dev predictions for fold-aligned calibration
    print(f"[DIAG] config.dev_pred_path: {config.dev_pred_path}")
    dev_pred_frame = pd.read_csv(config.dev_pred_path)
    print(f"[DIAG] dev_pred_frame.columns: {list(dev_pred_frame.columns)}")
    for fold_idx in range(config.n_splits):
        col_name = f"fold{fold_idx}_pred"
        dev_frame[col_name] = dev_pred_frame[col_name].to_numpy()

    extractor = ClosedTrackFeatureExtractorV5(train_frame)
    train_features = extractor.transform(train_frame, bert_pred=train_frame["base_prediction"].to_numpy())
    
    # Calculate dev base prediction mean first so we can pass it to the extractor
    dev_fold_cols = [f"fold{fold_idx}_pred" for fold_idx in range(config.n_splits)]
    dev_frame["base_prediction"] = dev_frame[dev_fold_cols].mean(axis=1)
    
    dev_features = extractor.transform(dev_frame, bert_pred=dev_frame["base_prediction"].to_numpy())

    # --- LEAKAGE PREVENTION ---
    # Drop features that rely on global target statistics (GLMM_score) to prevent OOF data leakage
    leak_cols = [
        "POS_Difficulty_Avg", "POS_Difficulty_Std", 
        "Len_Difficulty_Avg", "Clue_Pattern_Std",
        "Freq_Length_Diff_Gap", 
        "BERT_Residual_by_POS", "BERT_Residual_by_Length"
    ]
    train_features = train_features.drop(columns=[c for c in leak_cols if c in train_features.columns])
    dev_features = dev_features.drop(columns=[c for c in leak_cols if c in dev_features.columns])

    # Use 'base_prediction' for train, and for dev use mean of fold predictions
    train_matrix = _build_stage2_matrix(train_features, train_frame["base_prediction"])
    # For dev, create a mean prediction column for compatibility, but preserve all fold columns for stacking
    dev_matrix = _build_stage2_matrix(dev_features, dev_frame["base_prediction"])
    # Add fold-aligned columns to dev_matrix for stacking
    for col in dev_fold_cols:
        dev_matrix[col] = dev_frame[col]
    train_matrix, dev_matrix = _finalize_matrices(train_matrix, dev_matrix)

    y_train = train_frame["score"].to_numpy(dtype=float)
    y_dev = dev_frame["score"].to_numpy(dtype=float)
    base_train = train_frame["base_prediction"].to_numpy(dtype=float)
    base_dev = dev_frame["base_prediction"].to_numpy(dtype=float)

    # --- Kaggle Trick: Feature Selection to prevent overfitting on naive features ---
    from lightgbm import LGBMRegressor
    selector = LGBMRegressor(n_estimators=100, random_state=config.seed, n_jobs=-1, verbosity=-1)
    # Fit selector to predict residuals for more targeted feature importance
    selector.fit(train_matrix, y_train - base_train)
    importances = pd.Series(selector.feature_importances_, index=train_matrix.columns)
    
    # Store feature importances for analysis
    feature_importance_dict = importances.sort_values(ascending=False).to_dict()
    
    # Always keep base predictions and any base interaction terms
    essential_cols = [c for c in train_matrix.columns if "base" in c.lower()]
    # Keep top K features that actually help predict residuals
    top_features = importances.nlargest(config.top_k_features).index.tolist()
    final_cols = list(set(top_features + essential_cols))
    
    train_matrix = train_matrix[final_cols]
    
    # Ensure fold columns are preserved in dev_matrix
    dev_final_cols = final_cols.copy()
    for col in dev_fold_cols:
        if col not in dev_final_cols:
            dev_final_cols.append(col)
    dev_matrix = dev_matrix[dev_final_cols]
    # -----------------------------------------------------------------------------

    base_oof_rmse = float(root_mean_squared_error(y_train, base_train))
    base_dev_rmse = float(root_mean_squared_error(y_dev, base_dev))
    
    baseline_metrics = {
        "train_rmse": base_oof_rmse,
        "train_pearson": _safe_pearson(y_train, base_train),
        "dev_rmse": base_dev_rmse,
        "dev_pearson": _safe_pearson(y_dev, base_dev),
    }

    model_results: Dict[str, Dict[str, Any]] = {}
    for model_name in model_names:
        for target_mode in ("direct", "residual"):
            experiment_name = f"{model_name}_{target_mode}"
            model_results[experiment_name] = _run_single_experiment(
                model_name=model_name,
                target_mode=target_mode,
                train_matrix=train_matrix,
                dev_matrix=dev_matrix,
                y_train=y_train,
                y_dev=y_dev,
                base_train=base_train,
                base_dev=base_dev,
                n_splits=config.n_splits,
                seed=config.seed,
            )

    blend_sources = {"base_prediction": base_train}
    blend_sources.update(
        {name: result["oof_prediction"] for name, result in model_results.items()}
    )
    blend_weights, blend_oof, blend_oof_rmse = optimize_blend(y_train, blend_sources)
    blend_dev = np.zeros(len(dev_frame), dtype=float)
    for name, weight in blend_weights.items():
        if name == "base_prediction":
            blend_dev += weight * base_dev
        else:
            dev_prediction = cast(np.ndarray, model_results[name]["dev_prediction"])
            blend_dev += weight * dev_prediction

    blend_metrics = {
        "weights": blend_weights,
        "oof_rmse": float(blend_oof_rmse),
        "oof_pearson": _safe_pearson(y_train, blend_oof),
        "dev_rmse": float(root_mean_squared_error(y_dev, blend_dev)),
        "dev_pearson": _safe_pearson(y_dev, blend_dev),
    }

    best_model_name, best_model_result = _select_best_model(model_results)

    candidate_predictions: Dict[str, tuple[np.ndarray, np.ndarray]] = {
        "base_prediction": (base_train, base_dev),
        **{
            name: (
                cast(np.ndarray, result["oof_prediction"]),
                cast(np.ndarray, result["dev_prediction"]),
            )
            for name, result in model_results.items()
        },
        "blend": (blend_oof, blend_dev),
    }
    best_oof_source = min(
        candidate_predictions,
        key=lambda name: root_mean_squared_error(y_train, candidate_predictions[name][0]),
    )
    selected_train_prediction, selected_dev_prediction = candidate_predictions[best_oof_source]
    final_train_prediction, final_dev_prediction, postprocess_summary = _run_oof_gated_postprocessing(
        selected_train_prediction,
        selected_dev_prediction,
        base_train,
        base_dev,
        y_train,
    )
    best_dev_rmse = float(root_mean_squared_error(y_dev, final_dev_prediction))
    blend_dev_rmse = blend_metrics["dev_rmse"]
    best_single_oof_rmse = float(cast(float, best_model_result["oof_rmse"]))

    metrics_payload = {
        "config": asdict(config),
        "baseline_stage1": baseline_metrics,
        "improvement_waterfall": {
            "1_stage1_baseline_oof_rmse": base_oof_rmse,
            "1_stage1_baseline_dev_rmse": base_dev_rmse,
            "2_best_single_model_oof_rmse": best_single_oof_rmse,
            "3_ensemble_blend_oof_rmse": blend_oof_rmse,
            "3_ensemble_blend_dev_rmse": blend_dev_rmse,
            "4_final_postprocessed_dev_rmse": best_dev_rmse,
            "summary_oof_rmse_gain": base_oof_rmse - blend_oof_rmse,
            "summary_dev_rmse_gain_before_postprocess": base_dev_rmse - blend_dev_rmse,
            "summary_dev_rmse_gain_after_postprocess": base_dev_rmse - best_dev_rmse
        },
        "feature_importances": feature_importance_dict,
        "selected_features_count": len(final_cols),
        "experiments": {
            name: {
                key: value
                for key, value in result.items()
                if key not in {"oof_prediction", "dev_prediction"}
            }
            for name, result in model_results.items()
        },
        "blend": blend_metrics,
        "best_oof_model": best_model_name,
        "best_oof_rmse": best_single_oof_rmse,
        "best_oof_source": best_oof_source,
        "best_dev_rmse_before_postprocess": float(
            root_mean_squared_error(y_dev, selected_dev_prediction)
        ),
        "best_dev_rmse_after_postprocess": best_dev_rmse,
        "postprocessing": postprocess_summary,
        "notes": [
            "Train prediction comparison is only fair when the supplied train predictions are out-of-fold.",
            "Dev metrics use the full-train calibrator fitted after cross-validation.",
            "LLRD is intentionally disabled/not recommended in this repository default configuration.",
        ],
    }

    train_prediction_columns = {
        "base_prediction": base_train,
        **{f"{name}_pred": result["oof_prediction"] for name, result in model_results.items()},
        "blend_pred": blend_oof,
        "selected_pred": selected_train_prediction,
        "final_prediction": final_train_prediction,
    }
    dev_prediction_columns = {
        "base_prediction": base_dev,
        **{f"{name}_pred": result["dev_prediction"] for name, result in model_results.items()},
        "blend_pred": blend_dev,
        "selected_pred": selected_dev_prediction,
        "final_prediction": final_dev_prediction,
    }

    metrics_path = output_dir / "calibration_metrics.json"
    train_predictions_path = output_dir / "train_calibration_predictions.csv"
    dev_predictions_path = output_dir / "dev_calibration_predictions.csv"
    feature_columns_path = output_dir / "stage2_feature_columns.json"

    save_json(metrics_payload, metrics_path)

    _save_prediction_frame(
        frame=train_frame,
        path=train_predictions_path,
        score_column="GLMM_score",
        prediction_columns=train_prediction_columns,
    )
    _save_prediction_frame(
        frame=dev_frame,
        path=dev_predictions_path,
        score_column="GLMM_score",
        prediction_columns=dev_prediction_columns,
    )

    save_json({"feature_columns": train_matrix.columns.tolist()}, feature_columns_path)

    return CalibrationResult(
        metrics_path=str(metrics_path),
        train_predictions_path=str(train_predictions_path),
        dev_predictions_path=str(dev_predictions_path),
        feature_columns_path=str(feature_columns_path),
        best_oof_model=best_model_name,
        best_oof_rmse=float(cast(float, best_model_result["oof_rmse"])),
        baseline_dev_rmse=float(baseline_metrics["dev_rmse"]),
        best_dev_rmse=float(best_dev_rmse),
    )
