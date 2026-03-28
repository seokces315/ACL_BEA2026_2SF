import argparse


# Function to parse args
def parse_args():
    # Define argparser
    arg_parser = argparse.ArgumentParser(description="2026 BEA Shared Task settings")

    # Add argument
    arg_parser.add_argument("--seed", default=42, type=int)
    arg_parser.add_argument(
        "--train_dataset", default="kvl_shared_task_es_train.csv", type=str
    )
    arg_parser.add_argument(
        "--dev_dataset", default="kvl_shared_task_es_dev.csv", type=str
    )
    arg_parser.add_argument(
        "--test_dataset", default="kvl_shared_task_es_test.csv", type=str
    )
    arg_parser.add_argument("--n_bins", default=10, type=int)
    arg_parser.add_argument(
        "--model_id", default="FacebookAI/xlm-roberta-base", type=str
    )
    arg_parser.add_argument(
        "--criterion_type", default="MSE", type=str, help="Loss function"
    )
    arg_parser.add_argument("--delta", default=1.0, type=float, help="Margin factor")
    arg_parser.add_argument(
        "--pooling_type", default="CLS", type=str, help="Method for representation"
    )
    arg_parser.add_argument(
        "--target_type", default="MEAN", type=str, help="Target pooling type"
    )
    arg_parser.add_argument(
        "--fusion_type", default="GF", type=str, help="Field fusion type"
    )
    arg_parser.add_argument(
        "--proj_dim", default=128, type=int, help="Projection dimension"
    )
    arg_parser.add_argument(
        "--head_type", default="LINEAR", type=str, help="Projection type"
    )
    arg_parser.add_argument("--r", default=4, type=int, help="Reduction scale")
    arg_parser.add_argument("--dropout", default=0.1, type=float, help="Dropout rate")
    arg_parser.add_argument(
        "--n_splits", default=5, type=int, help="Number of folds for cross-validation"
    )
    arg_parser.add_argument(
        "--goal", default="", type=str, help="Current Experiment's type"
    )
    arg_parser.add_argument(
        "--template_type", default="BA", type=str, help="Dataset's prompt type"
    )
    arg_parser.add_argument(
        "--batch_size", default=8, type=int, help="Batch size per device"
    )
    arg_parser.add_argument(
        "--accum_steps", default=2, type=int, help="Number of accumulation steps"
    )
    arg_parser.add_argument(
        "--num_epochs", default=3, type=int, help="Total number of training epochs"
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

    # Return args
    args = arg_parser.parse_args()

    return args
