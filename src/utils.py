import os
import random
from pathlib import Path

import torch
import json

import numpy as np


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
    save_json(results, result_path)


# Append final RMSE and Pearson scores to the result JSON
def add_final_results(result_path, rmse, pearson):
    # Load existing result json
    with open(result_path, "r") as f:
        results = json.load(f)

    # A final ensemble evaluation metrics
    results["final_rmse"] = float(rmse)
    results["final_pearson"] = float(pearson)

    # Save updated results
    save_json(results, result_path)


# Save a dictionary as JSON
def save_json(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
