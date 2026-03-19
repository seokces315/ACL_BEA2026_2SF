from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import List, Optional, cast

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from src.data import KVLDataset, get_stage1_special_tokens, load_data
from src.model.metrics import compute_metrics
from src.model.model import (
    assign_bin_labels,
    compute_bin_centers,
    get_encoder_model,
    load_encoder,
)
from src.model.trainer import build_data_collator, ensemble_predictions
from src.utils import add_final_results, save_cv_results, save_json, set_seed, supports_bf16


@dataclass
class Stage1Config:
    train_data_path: str
    dev_data_path: str
    output_dir: str
    seed: int = 42
    model_id: str = "microsoft/mdeberta-v3-base"
    criterion_type: str = "MSE"
    delta: float = 1.0
    pooling_type: str = "CLS"
    head_type: str = "LINEAR"
    r: int = 4
    dropout: float = 0.1
    n_splits: int = 5
    batch_size: int = 8
    accum_steps: int = 2
    num_epochs: int = 3
    learning_rate: float = 2e-5
    scheduler_type: str = "linear"
    optimizer: str = "adamw_torch"
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 1e-4
    freeze_embeddings_only: bool = True
    input_format: str = "marker"
    add_marker_tokens: bool = True
    prediction_head: str = "ordinal_residual"
    num_ordinal_bins: int = 5
    bin_loss_weight: float = 0.35
    residual_scale: float = 1.25
    hard_sample_oversample: bool = True
    oversample_threshold: float = -2.0
    oversample_factor: int = 3
    use_dynamic_weighting: bool = True
    extreme_weight: float = 2.0
    tail_weight: float = 1.2
    llrd_enabled: bool = False
    llrd_note: str = "not_recommended"


@dataclass
class Stage1Result:
    metrics_path: str
    train_predictions_path: str
    dev_predictions_path: str
    train_rmse: float
    dev_rmse: float
    final_pearson: float


def _build_dynamic_weights(
    y_values: np.ndarray,
    extreme_threshold: float = -2.0,
    tail_threshold: float = 2.5,
    extreme_weight: float = 2.0,
    tail_weight: float = 1.2,
) -> np.ndarray:
    weights = np.ones(len(y_values), dtype=np.float32)
    weights[y_values < extreme_threshold] *= extreme_weight
    weights[y_values > tail_threshold] *= tail_weight
    return weights


def _oversample_hard_examples(
    frame: pd.DataFrame,
    sample_weights: np.ndarray,
    bin_labels: np.ndarray,
    threshold: float,
    factor: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if factor <= 1:
        return frame.reset_index(drop=True), sample_weights, bin_labels

    hard_mask = frame["score"].to_numpy(dtype=float) < threshold
    if not hard_mask.any():
        return frame.reset_index(drop=True), sample_weights, bin_labels

    extra_frames = [frame]
    extra_weights = [sample_weights]
    extra_bins = [bin_labels]
    for _ in range(factor - 1):
        extra_frames.append(frame.loc[hard_mask])
        extra_weights.append(sample_weights[hard_mask])
        extra_bins.append(bin_labels[hard_mask])

    return (
        pd.concat(extra_frames, ignore_index=True).reset_index(drop=True),
        np.concatenate(extra_weights).astype(np.float32),
        np.concatenate(extra_bins).astype(np.int64),
    )


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        corr, _ = pearsonr(y_true, y_pred)
        corr = float(cast(float, corr))
        if np.isnan(corr):
            return 0.0
        return corr
    except Exception:
        return 0.0


def _extract_prediction_array(predictions: object) -> np.ndarray:
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    return np.asarray(predictions).reshape(-1)


def _create_training_args(config: Stage1Config, fold_output_dir: Path) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(fold_output_dir),
        overwrite_output_dir=True,
        do_train=True,
        do_eval=True,
        label_names=["labels"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=15,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.accum_steps,
        num_train_epochs=config.num_epochs,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.scheduler_type,
        optim=config.optimizer,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        load_best_model_at_end=True,
        metric_for_best_model="rmse",
        greater_is_better=False,
        save_total_limit=1,
        remove_unused_columns=False,
        report_to=[],
        bf16=supports_bf16(),
        fp16=not supports_bf16(),
        disable_tqdm=False,
        seed=config.seed,
        data_seed=config.seed,
    )


def _load_prediction_series(prediction_path: str, expected_size: int) -> np.ndarray:
    prediction_frame = pd.read_csv(prediction_path)
    if "prediction" not in prediction_frame.columns:
        raise ValueError(f"Missing 'prediction' column in {prediction_path}")

    predictions = prediction_frame["prediction"].to_numpy(dtype=float)
    if len(predictions) != expected_size:
        raise ValueError(
            f"Prediction length mismatch for {prediction_path}: "
            f"expected {expected_size}, found {len(predictions)}"
        )
    return predictions


def load_saved_stage1_result(
    train_data_path: str,
    dev_data_path: str,
    train_predictions_path: str,
    dev_predictions_path: str,
    metrics_path: Optional[str] = None,
) -> Stage1Result:
    train_df = load_data(train_data_path)
    dev_df = load_data(dev_data_path)

    train_predictions = _load_prediction_series(train_predictions_path, len(train_df))
    dev_predictions = _load_prediction_series(dev_predictions_path, len(dev_df))

    y_train = train_df["score"].to_numpy(dtype=float)
    y_dev = dev_df["score"].to_numpy(dtype=float)

    return Stage1Result(
        metrics_path=metrics_path or "",
        train_predictions_path=train_predictions_path,
        dev_predictions_path=dev_predictions_path,
        train_rmse=float(root_mean_squared_error(y_train, train_predictions)),
        dev_rmse=float(root_mean_squared_error(y_dev, dev_predictions)),
        final_pearson=_safe_pearson(y_dev, dev_predictions),
    )


def run_stage1_pipeline(config: Stage1Config) -> Stage1Result:
    set_seed(config.seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_data(config.train_data_path)
    dev_df = load_data(config.dev_data_path)
    y_train = train_df["score"].to_numpy(dtype=float)
    y_dev = dev_df["score"].to_numpy(dtype=float)

    bin_centers, bin_edges = compute_bin_centers(
        y_train,
        num_bins=config.num_ordinal_bins,
    )
    full_train_bin_labels = assign_bin_labels(
        y_train,
        num_bins=config.num_ordinal_bins,
        bin_edges=bin_edges,
    )
    dev_bin_labels = assign_bin_labels(
        y_dev,
        num_bins=config.num_ordinal_bins,
        bin_edges=bin_edges,
    )

    additional_special_tokens = get_stage1_special_tokens(
        input_format=config.input_format,
        add_marker_tokens=config.add_marker_tokens,
    )

    splitter = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.seed)
    oof_predictions = np.zeros(len(train_df), dtype=float)
    dev_fold_predictions: List[np.ndarray] = []
    fold_results = []

    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(train_df), start=1):
        print(f"[Stage1] Fold {fold_idx}/{config.n_splits}")
        fold_dir = output_dir / f"fold_{fold_idx}"

        fold_train_df = train_df.iloc[train_idx].reset_index(drop=True)
        fold_valid_df = train_df.iloc[valid_idx].reset_index(drop=True)
        fold_train_bin_labels = full_train_bin_labels[train_idx]
        fold_valid_bin_labels = full_train_bin_labels[valid_idx]

        if config.use_dynamic_weighting:
            fold_train_weights = _build_dynamic_weights(
                fold_train_df["score"].to_numpy(dtype=float),
                extreme_threshold=config.oversample_threshold,
                extreme_weight=config.extreme_weight,
                tail_weight=config.tail_weight,
            )
        else:
            fold_train_weights = np.ones(len(fold_train_df), dtype=np.float32)

        if config.hard_sample_oversample:
            fold_train_df, fold_train_weights, fold_train_bin_labels = _oversample_hard_examples(
                fold_train_df,
                fold_train_weights,
                fold_train_bin_labels,
                threshold=config.oversample_threshold,
                factor=config.oversample_factor,
            )

        tokenizer, encoder = load_encoder(
            config.model_id,
            additional_special_tokens=additional_special_tokens,
        )
        model = get_encoder_model(
            encoder=encoder,
            criterion_type=config.criterion_type,
            delta=config.delta,
            pooling_type=config.pooling_type,
            head_type=config.head_type,
            r=config.r,
            dropout=config.dropout,
            prediction_head=config.prediction_head,
            freeze_embeddings_only=config.freeze_embeddings_only,
            bin_centers=bin_centers,
            bin_loss_weight=config.bin_loss_weight,
            residual_scale=config.residual_scale,
        )

        train_dataset = KVLDataset(
            fold_train_df,
            input_format=config.input_format,
            sample_weights=fold_train_weights,
            bin_labels=fold_train_bin_labels,
        )
        valid_dataset = KVLDataset(
            fold_valid_df,
            input_format=config.input_format,
            bin_labels=fold_valid_bin_labels,
        )
        dev_dataset = KVLDataset(
            dev_df,
            input_format=config.input_format,
            bin_labels=dev_bin_labels,
        )

        trainer = Trainer(
            model=model,
            args=_create_training_args(config, fold_dir),
            train_dataset=train_dataset,
            eval_dataset=valid_dataset,
            data_collator=build_data_collator(tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=config.early_stopping_patience,
                    early_stopping_threshold=config.early_stopping_threshold,
                )
            ],
        )

        trainer.train()
        valid_output = trainer.predict(valid_dataset)
        dev_output = trainer.predict(dev_dataset)

        valid_predictions = _extract_prediction_array(valid_output.predictions)
        dev_predictions = _extract_prediction_array(dev_output.predictions)

        oof_predictions[valid_idx] = valid_predictions
        dev_fold_predictions.append(dev_predictions)

        fold_metric = trainer.evaluate(valid_dataset)
        fold_results.append(fold_metric)

        del trainer
        del model
        del encoder
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save OOF predictions for train
    train_predictions_path = output_dir / "train_oof_predictions.csv"
    # Save en_target_word with prediction
    if "en_target_word" in train_df.columns:
        pd.DataFrame({
            "en_target_word": train_df["en_target_word"],
            "prediction": oof_predictions
        }).to_csv(train_predictions_path, index=False)
    else:
        pd.DataFrame({
            "prediction": oof_predictions
        }).to_csv(train_predictions_path, index=False)
    train_rmse = float(root_mean_squared_error(y_train, oof_predictions))
    # Save per-fold dev predictions for fold-aligned stacking
    dev_predictions_path = output_dir / "dev_predictions.csv"
    # Save fold-aligned dev predictions with correct column names
    dev_pred_data = {}
    for fold_idx in range(config.n_splits):
        dev_pred_data[f"fold{fold_idx}_pred"] = dev_fold_predictions[fold_idx]
    dev_pred_data["prediction"] = np.mean(np.column_stack(dev_fold_predictions), axis=1)
    if "en_target_word" in dev_df.columns:
        dev_pred_data["en_target_word"] = dev_df["en_target_word"]
    dev_pred_df = pd.DataFrame(dev_pred_data)
    dev_pred_df.to_csv(dev_predictions_path, index=False)

    # For legacy compatibility, also save mean ensemble prediction
    dev_predictions = np.mean(np.column_stack(dev_fold_predictions), axis=1)
    dev_rmse = float(root_mean_squared_error(y_dev, dev_predictions))
    dev_pearson = _safe_pearson(y_dev, dev_predictions)
    metrics_path = output_dir / "stage1_metrics.json"
    save_cv_results(fold_results, metrics_path)
    add_final_results(metrics_path, dev_rmse, dev_pearson)
    with open(metrics_path, "r") as fp:
        metrics_payload = json.load(fp)

    metrics_payload.update(
        {
            "config": asdict(config),
            "train_rmse": train_rmse,
            "train_pearson": _safe_pearson(y_train, oof_predictions),
            "dev_rmse": dev_rmse,
            "dev_pearson": dev_pearson,
            "train_predictions_path": str(train_predictions_path),
            "dev_predictions_path": str(dev_predictions_path),
        }
    )
    save_json(metrics_payload, metrics_path)

    return Stage1Result(
        metrics_path=str(metrics_path),
        train_predictions_path=str(train_predictions_path),
        dev_predictions_path=str(dev_predictions_path),
        train_rmse=train_rmse,
        dev_rmse=dev_rmse,
        final_pearson=dev_pearson,
    )
