from src.calibration.pipeline import CalibrationConfig, run_calibration_pipeline

config = CalibrationConfig(
    train_data_path="outputs/full_pipeline/stage1_encoder/train_oof_predictions.csv",
    dev_data_path="outputs/full_pipeline/stage1_encoder/dev_predictions.csv",
    train_pred_path="outputs/full_pipeline/stage1_encoder/train_oof_predictions.csv",
    dev_pred_path="outputs/full_pipeline/stage1_encoder/dev_predictions.csv",
    output_dir="outputs/full_pipeline/stage2_calibration",
    n_splits=5,
    seed=42,
    feature_set="all",
    models=("lightgbm", "xgboost", "ridge"),
)
run_calibration_pipeline(config)