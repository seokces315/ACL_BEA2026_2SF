from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import root_mean_squared_error


MODEL_ALIASES = {
    "lgbm": "lightgbm",
    "lightgbm": "lightgbm",
    "xgb": "xgboost",
    "xgboost": "xgboost",
    "ridge": "ridge",
}


def normalize_model_names(model_names: Iterable[str]) -> List[str]:
    normalized = []
    for name in model_names:
        key = name.strip().lower()
        if key not in MODEL_ALIASES:
            raise ValueError(f"Unsupported calibration model: {name}")
        mapped = MODEL_ALIASES[key]
        if mapped not in normalized:
            normalized.append(mapped)
    return normalized


def ensure_model_dependencies(model_names: Iterable[str]) -> None:
    missing = []
    for model_name in normalize_model_names(model_names):
        try:
            if model_name == "lightgbm":
                import lightgbm  # noqa: F401
            elif model_name == "xgboost":
                import xgboost  # noqa: F401
        except ImportError:
            missing.append(model_name)

    if missing:
        missing_text = ", ".join(missing)
        raise ImportError(
            f"Missing calibration dependencies: {missing_text}. "
            "Install them with `pip install lightgbm xgboost`."
        )


def build_regressor(model_name: str, seed: int):
    model_name = MODEL_ALIASES.get(model_name.lower(), model_name.lower())

    if model_name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        
        return make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0, random_state=seed)
        )

    if model_name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=100,          # Reduced from 700
            learning_rate=0.03,
            num_leaves=7,              # Reduced from 31
            min_child_samples=50,      # Increased from 20 (require more samples per leaf)
            subsample=0.8,             
            colsample_bytree=0.8,
            reg_alpha=0.5,             # Increased regularization
            reg_lambda=2.0,            # Increased regularization
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )

    if model_name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=100,          # Reduced from 700
            learning_rate=0.03,
            max_depth=3,               # Reduced from 6
            min_child_weight=10.0,     # Increased from 2.0 (require more weight per child)
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,             # Increased regularization
            reg_lambda=2.0,            # Increased regularization
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
        )

    raise ValueError(f"Unsupported model name: {model_name}")


def optimize_blend(
    y_true: np.ndarray,
    prediction_map: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], np.ndarray, float]:
    names = list(prediction_map.keys())
    matrix = np.column_stack([prediction_map[name] for name in names])

    if matrix.shape[1] == 1:
        blended = matrix[:, 0]
        return {names[0]: 1.0}, blended, root_mean_squared_error(y_true, blended)

    x0 = np.full(matrix.shape[1], 1.0 / matrix.shape[1], dtype=float)
    bounds = [(0.0, 1.0)] * matrix.shape[1]
    constraints = ({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},)

    def objective(weights: np.ndarray) -> float:
        blended_pred = matrix @ weights
        return root_mean_squared_error(y_true, blended_pred)

    result = minimize(objective, x0=x0, bounds=bounds, constraints=constraints)
    if not result.success:
        weights = x0
    else:
        weights = result.x

    blended = matrix @ weights
    score = root_mean_squared_error(y_true, blended)
    weight_map = {name: float(weight) for name, weight in zip(names, weights)}
    return weight_map, blended, score
