import argparse


def _add_shared_data_args(arg_parser):
    arg_parser.add_argument("--seed", default=3407, type=int)
    arg_parser.add_argument(
        "--train_dataset", default="kvl_shared_task_es_train.csv", type=str
    )
    arg_parser.add_argument(
        "--dev_dataset", default="kvl_shared_task_es_dev.csv", type=str
    )


def _add_shared_calibration_args(arg_parser):
    _add_shared_data_args(arg_parser)
    arg_parser.add_argument(
        "--feature_set", default="all", choices=["all", "white", "gray"]
    )
    arg_parser.add_argument(
        "--models",
        nargs="+",
        default=["lightgbm", "xgboost", "ridge"],
        help="Calibration models to run",
    )
    arg_parser.add_argument(
        "--top_k_features",
        default=10,
        type=int,
        help="Number of top features to keep during feature selection (Kaggle trick)",
    )
    arg_parser.add_argument(
        "--n_splits", default=5, type=int, help="Number of folds for cross-validation"
    )


def _add_shared_stage1_model_args(arg_parser):
    arg_parser.add_argument("--n_bins", default=10, type=int)
    arg_parser.add_argument(
        "--model_id", default="FacebookAI/xlm-roberta-large", type=str
    )
    arg_parser.add_argument(
        "--criterion_type", default="MSE", type=str, help="Loss function"
    )
    arg_parser.add_argument("--delta", default=1.0, type=float, help="Margin factor")
    arg_parser.add_argument(
        "--pooling_type", default="MEAN", type=str, help="Method for representation"
    )
    arg_parser.add_argument(
        "--head_type", default="LINEAR", type=str, help="Projection type"
    )
    arg_parser.add_argument("--r", default=4, type=int, help="Reduction scale")
    arg_parser.add_argument("--dropout", default=0.1, type=float, help="Dropout rate")
    arg_parser.add_argument(
        "--batch_size", default=32, type=int, help="Batch size per device"
    )
    arg_parser.add_argument(
        "--accum_steps", default=1, type=int, help="Number of accumulation steps"
    )
    arg_parser.add_argument(
        "--num_epochs", default=30, type=int, help="Total number of training epochs"
    )
    arg_parser.add_argument(
        "--learning_rate", default=2e-5, type=float, help="Initial learning rate"
    )
    arg_parser.add_argument(
        "--scheduler_type", default="linear", type=str, help="LR scheduler type"
    )
    arg_parser.add_argument(
        "--optimizer", default="adamw_torch", type=str, help="Optimizer type"
    )
    arg_parser.add_argument(
        "--weight_decay", default=0.01, type=float, help="Weight decay coefficient"
    )
    arg_parser.add_argument(
        "--warmup_ratio", default=0.1, type=float, help="Ratio of total training steps"
    )
    arg_parser.add_argument(
        "--early_stopping_patience", default=5, type=int, help="Number of steps to wait"
    )
    arg_parser.add_argument(
        "--early_stopping_threshold", default=1e-4, type=float, help="Min improvement"
    )
    arg_parser.add_argument(
        "--freeze_embeddings_only",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Freeze encoder embeddings only (recommended).",
    )
    arg_parser.add_argument(
        "--input_format",
        default="marker",
        choices=["plain", "marker"],
        help="Stage-1 prompt format. Marker format is recommended.",
    )
    arg_parser.add_argument(
        "--add_marker_tokens",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Register marker tokens as tokenizer special tokens.",
    )
    arg_parser.add_argument(
        "--prediction_head",
        default="ordinal_residual",
        choices=["plain", "ordinal_residual"],
        help="Stage-1 prediction head.",
    )
    arg_parser.add_argument(
        "--num_ordinal_bins", default=5, type=int, help="Number of ordinal bins"
    )
    arg_parser.add_argument(
        "--bin_loss_weight", default=0.35, type=float, help="Ordinal CE loss weight"
    )
    arg_parser.add_argument(
        "--residual_scale", default=1.25, type=float, help="Bound on residual head"
    )
    arg_parser.add_argument(
        "--hard_sample_oversample",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Oversample difficult low-score examples.",
    )
    arg_parser.add_argument(
        "--oversample_threshold",
        default=-2.0,
        type=float,
        help="Score threshold for hard-sample oversampling.",
    )
    arg_parser.add_argument(
        "--oversample_factor",
        default=3,
        type=int,
        help="Total replication factor for hard samples.",
    )
    arg_parser.add_argument(
        "--use_dynamic_weighting",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Apply label-aware sample weighting.",
    )
    arg_parser.add_argument(
        "--extreme_weight",
        default=2.0,
        type=float,
        help="Sample weight multiplier for hard low-score items.",
    )
    arg_parser.add_argument(
        "--tail_weight",
        default=1.2,
        type=float,
        help="Sample weight multiplier for easy high-score tail items.",
    )


# Function to parse args
def parse_args():
    # Define argparser
    arg_parser = argparse.ArgumentParser(description="2026 BEA Shared Task settings")

    # Add argument
    _add_shared_data_args(arg_parser)
    arg_parser.add_argument(
        "--n_splits", default=5, type=int, help="Number of folds for cross-validation"
    )
    _add_shared_stage1_model_args(arg_parser)

    # Return args
    args = arg_parser.parse_args()

    return args


# Function to parse stage-2 calibration args
def parse_calibration_args():
    # Define argparser
    arg_parser = argparse.ArgumentParser(
        description="2026 BEA Shared Task calibration settings"
    )

    # Add argument
    _add_shared_calibration_args(arg_parser)
    arg_parser.add_argument("--train_pred_path", default=None, type=str)
    arg_parser.add_argument("--dev_pred_path", default=None, type=str)
    arg_parser.add_argument("--train_pred_column", default="prediction", type=str)
    arg_parser.add_argument("--dev_pred_column", default="prediction", type=str)
    arg_parser.add_argument(
        "--output_dir", default="outputs/calibration", type=str
    )

    # Return args
    args = arg_parser.parse_args()

    return args


# Function to parse end-to-end pipeline args
def parse_main_args():
    # Define argparser
    arg_parser = argparse.ArgumentParser(
        description="2026 BEA Shared Task end-to-end pipeline settings"
    )

    # Add argument
    _add_shared_calibration_args(arg_parser)
    arg_parser.add_argument(
        "--stage1_method", default="encoder", choices=["encoder", "mean"], type=str
    )
    arg_parser.add_argument("--stage1_train_pred_path", default=None, type=str)
    arg_parser.add_argument("--stage1_dev_pred_path", default=None, type=str)
    arg_parser.add_argument("--stage1_metrics_path", default=None, type=str)
    _add_shared_stage1_model_args(arg_parser)
    arg_parser.add_argument("--output_dir", default="outputs/full_pipeline", type=str)

    # Return args
    args = arg_parser.parse_args()

    return args
