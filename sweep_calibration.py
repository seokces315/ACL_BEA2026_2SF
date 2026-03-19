import sys
from src.calibration.pipeline import CalibrationConfig, run_calibration_pipeline

def main():
    print("Starting Calibration Feature Sweep...")
    best_k = None
    best_rmse = 999.0
    results = {}
    
    train_csv = "data/train/es/kvl_shared_task_es_train.csv"
    dev_csv = "data/dev/es/kvl_shared_task_es_dev.csv"
    train_pred = "outputs/full_pipeline/stage1_encoder/train_oof_predictions.csv"
    dev_pred = "outputs/full_pipeline/stage1_encoder/dev_predictions.csv"
    
    for k in [10, 20, 30, 40, 50, 64]:
        print(f"\n--- Running for top_k_features = {k} ---")
        config = CalibrationConfig(
            train_data_path=train_csv,
            dev_data_path=dev_csv,
            output_dir=f"outputs/calibration_sweep/k_{k}",
            train_pred_path=train_pred,
            dev_pred_path=dev_pred,
            top_k_features=k,
            models=("lightgbm", "xgboost", "ridge"),
            seed=3407
        )
        res = run_calibration_pipeline(config)
        print(f"K={k} -> Best Dev RMSE: {res.best_dev_rmse:.5f} (Baseline: {res.baseline_dev_rmse:.5f})")
        results[k] = res.best_dev_rmse
        if res.best_dev_rmse < best_rmse:
            best_rmse = res.best_dev_rmse
            best_k = k
            
    print("\n" + "="*40)
    print("=== Feature Sweep Results ===")
    for k, rmse in results.items():
        mark = "⭐ (BEST)" if k == best_k else ""
        print(f"Top K: {k:2d} | Dev RMSE: {rmse:.5f} {mark}")
    print("="*40)

if __name__ == "__main__":
    main()
