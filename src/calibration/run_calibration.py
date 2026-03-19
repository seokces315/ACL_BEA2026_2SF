from __future__ import annotations

from src.argparser import parse_calibration_args
from src.calibration.pipeline import CalibrationConfig, run_calibration_pipeline
from src.data import resolve_dataset_path


def main():
    args = parse_calibration_args()
    config = CalibrationConfig(
        train_data_path=str(resolve_dataset_path(args.train_dataset, split="train")),
        dev_data_path=str(resolve_dataset_path(args.dev_dataset, split="dev")),
        output_dir=args.output_dir,
        train_pred_path=args.train_pred_path,
        dev_pred_path=args.dev_pred_path,
        train_pred_column=args.train_pred_column,
        dev_pred_column=args.dev_pred_column,
        feature_set=args.feature_set,
        top_k_features=args.top_k_features,
        models=tuple(args.models),
        n_splits=args.n_splits,
        seed=args.seed,
    )

    result = run_calibration_pipeline(config)
    print("[Calibration complete]")
    print(f"- metrics: {result.metrics_path}")
    print(f"- train predictions: {result.train_predictions_path}")
    print(f"- dev predictions: {result.dev_predictions_path}")
    print(f"- best OOF model: {result.best_oof_model}")
    print(f"- baseline dev RMSE: {result.baseline_dev_rmse:.6f}")
    print(f"- best dev RMSE: {result.best_dev_rmse:.6f}")


if __name__ == "__main__":
    main()
