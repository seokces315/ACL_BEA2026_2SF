import os
import random

import torch
import json

import numpy as np
import pandas as pd


# Seed configuration
def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Option
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)


# Check if the current CUDA device supports bfloat16
def supports_bf16():
    if not torch.cuda.is_available():
        return False

    major, _ = torch.cuda.get_device_capability()
    return major >= 8


# Save cross-validation results and aggregated metrics
def save_cv_results(fold_results, result_path):
    # Extract scores from each fold
    rmse_scores = [
        result.get("rmse", result.get("eval_rmse")) for result in fold_results
    ]
    pearson_scores = [
        result.get("pearson", result.get("eval_pearson")) for result in fold_results
    ]

    # Compute mean across folds
    mean_rmse = float(np.mean(rmse_scores))
    mean_pearson = float(np.mean(pearson_scores))

    # Organize fold-wise and aggregated results into a dictionary
    results = {
        "fold_rmse": rmse_scores,
        "fold_pearson": pearson_scores,
        "mean_rmse": mean_rmse,
        "mean_pearson": mean_pearson,
    }

    # Save results as a JSON file
    with open(result_path, "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


# Save OOF predictions as a CSV submission file
def save_oof_preds(item_ids, oof_preds, seed, model_alias, goal, run_name):
    # Create a DataFrame containing item IDs and their predicted scores
    pred_df = pd.DataFrame({"item_id": item_ids, "prediction": oof_preds})

    # Define the base directory where prediction files will be stored
    base_result_dir = f"../out"

    # Construct the output CSV file path using model alias and run name
    pred_path = os.path.join(
        base_result_dir, str(seed), f"{model_alias}{goal}", f"{run_name}_OOF.csv"
    )

    # Create the parent directory for the prediction file
    os.makedirs(os.path.dirname(pred_path), exist_ok=True)

    # Save predictions to CSV
    pred_df.to_csv(pred_path, index=False)


# Save final ensemble predictions as a CSV submission file
def save_submit_preds(item_ids, fold_preds, seed, model_alias, goal, run_name):
    # Create a DataFrame containing item IDs
    pred_df = pd.DataFrame({"item_id": item_ids})

    # Add one column per fold using OOF predictions
    n_splits = fold_preds.shape[1]
    for i in range(n_splits):
        pred_df[f"Fold_{i + 1}"] = fold_preds[:, i]

    # Define the base directory where prediction files will be stored
    base_result_dir = f"../out"

    # Construct the output CSV file path using model alias and run name
    pred_path = os.path.join(
        base_result_dir, str(seed), f"{model_alias}{goal}", f"{run_name}_SUBMIT.csv"
    )

    # Create the parent directory for the prediction file
    os.makedirs(os.path.dirname(pred_path), exist_ok=True)

    # Save predictions to CSV
    pred_df.to_csv(pred_path, index=False)


# Append ensemble RMSE and Pearson scores to the result JSON
def add_ensemble_results(result_path, rmse, pearson):
    # Load existing result json
    with open(result_path, "r") as f:
        results = json.load(f)

    # A final ensemble evaluation metrics
    results["ensemble_rmse"] = float(rmse)
    results["ensemble_pearson"] = float(pearson)

    # Save updated results
    with open(result_path, "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
