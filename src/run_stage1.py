from __future__ import annotations

from src.argparser import parse_args
from src.data import resolve_dataset_path
from src.stage1 import Stage1Config, run_stage1_pipeline


def main():
    args = parse_args()
    result = run_stage1_pipeline(
        Stage1Config(
            train_data_path=str(resolve_dataset_path(args.train_dataset, split="train")),
            dev_data_path=str(resolve_dataset_path(args.dev_dataset, split="dev")),
            output_dir="outputs/stage1",
            seed=args.seed,
            model_id=args.model_id,
            criterion_type=args.criterion_type,
            delta=args.delta,
            pooling_type=args.pooling_type,
            head_type=args.head_type,
            r=args.r,
            dropout=args.dropout,
            n_splits=args.n_splits,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            scheduler_type=args.scheduler_type,
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_threshold=args.early_stopping_threshold,
                freeze_embeddings_only=args.freeze_embeddings_only,
                input_format=args.input_format,
                add_marker_tokens=args.add_marker_tokens,
                prediction_head=args.prediction_head,
                num_ordinal_bins=args.num_ordinal_bins,
                bin_loss_weight=args.bin_loss_weight,
                residual_scale=args.residual_scale,
                hard_sample_oversample=args.hard_sample_oversample,
                oversample_threshold=args.oversample_threshold,
                oversample_factor=args.oversample_factor,
                use_dynamic_weighting=args.use_dynamic_weighting,
                extreme_weight=args.extreme_weight,
                tail_weight=args.tail_weight,
        )
    )

    print("[Stage1 complete]")
    print(f"- metrics: {result.metrics_path}")
    print(f"- train predictions: {result.train_predictions_path}")
    print(f"- dev predictions: {result.dev_predictions_path}")
    print(f"- train RMSE: {result.train_rmse:.6f}")
    print(f"- dev RMSE: {result.dev_rmse:.6f}")


if __name__ == "__main__":
    main()
