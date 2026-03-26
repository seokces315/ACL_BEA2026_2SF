from argparser import parse_args
from utils import set_seed, supports_bf16, save_cv_results, add_final_results
from data import load_data, KVLDataset
from model.trainer import build_data_collator, ensemble_predictions
from model.model import load_encoder, get_encoder_model
from model.metrics import create_compute_metrics, compute_metrics

from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
from transformers import AutoModel

from sklearn.model_selection import KFold, StratifiedKFold

from safetensors.torch import load_file

from sklearn.metrics import root_mean_squared_error
from scipy.stats import pearsonr

from pathlib import Path

import pandas as pd

import torch
import wandb
import os
import shutil

import warnings

warnings.filterwarnings("ignore")

import logging

logging.getLogger("transformers").setLevel(logging.ERROR)

from huggingface_hub.utils import logging

logging.set_verbosity_error()


# Return the grandparent directory path
def get_grandparent_dir():
    # Get the current file path
    current_path = Path(__file__)

    # Get the directory two levels above the current file
    grandparent_dir = current_path.parent.parent

    return grandparent_dir


# Main flow
def main(args):
    # Set seed for reproducibility
    set_seed(args.seed)

    # Choose dtype based on BF16 support
    bf16_available = supports_bf16()
    dtype = torch.bfloat16 if bf16_available else torch.float16

    # Define data path
    grandparent_path = get_grandparent_dir()
    train_data_path = f"{grandparent_path}/data/train/es/{args.train_dataset}"
    dev_data_path = f"{grandparent_path}/data/dev/es/{args.dev_dataset}"

    # Load data
    kvl_train_df = load_data(data_path=train_data_path)
    kvl_dev_df = load_data(data_path=dev_data_path)

    # # Create discrete bins from the continous score for stratified sampling
    # kvl_train_df["score_bin"] = pd.qcut(
    #     kvl_train_df["score"], q=args.n_bins, labels=False, duplicates="drop"
    # )

    # Extract a simplified model alias from model_id
    model_name = args.model_id.split("/")[-1]
    parts = model_name.split("-")
    model_alias = parts[0] if len(parts) == 1 else f"{parts[0]}-{parts[-1]}"
    run_name = f"{args.criterion_type}_{args.pooling_type}_{args.head_type}"

    # Create data collator
    tokenizer, _ = load_encoder(model_id=args.model_id)
    data_collator = build_data_collator(tokenizer)

    # Create a 5-fold cross-validator
    # kfold = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    kfold = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    # Iterate over each fold to obtain training and validation indices
    # fold_stats = list()
    best_model_dirs = list()
    fold_results = list()
    # for fold_idx, (train_idx, eval_idx) in enumerate(
    #     kfold.split(kvl_train_df, kvl_train_df["score_bin"])
    # ):
    for fold_idx, (train_idx, eval_idx) in enumerate(kfold.split(kvl_train_df)):
        # Use a different random seed for each fold
        set_seed(args.seed + fold_idx)

        # Initialize W%B only with project name
        project_name = f"Fold{fold_idx + 1}_{model_alias}_{args.seed}"
        wandb.init(project=project_name, name=run_name, reinit=True)

        # Split training DataFrame into the current fold's subset
        train_df = kvl_train_df.iloc[train_idx].copy()
        eval_df = kvl_train_df.iloc[eval_idx].copy()

        # # Compute normalization statistics from the training set
        # train_mean = train_df["score"].mean()
        # train_std = train_df["score"].std()
        # fold_stats.append((train_mean, train_std))

        # # Apply standardization using training statistics
        # train_df["score"] = (train_df["score"] - train_mean) / train_std
        # eval_df["score"] = (eval_df["score"] - train_mean) / train_std

        # Create dataset object for the current fold
        train_dataset = KVLDataset(df=train_df,template_type=args.template_type, tokenizer=tokenizer)
        eval_dataset = KVLDataset(df=eval_df,template_type=args.template_type, tokenizer=tokenizer)

        # Load tokenizer and pre-trained encoder
        _, encoder = load_encoder(model_id=args.model_id)

        # Build the downstream model with the encoder and task-specific head
        model = get_encoder_model(
            encoder=encoder,
            criterion_type=args.criterion_type,
            delta=args.delta,
            pooling_type=args.pooling_type,
            head_type=args.head_type,
            r=args.r,
            dropout=args.dropout,
        )

        # Define training arguments
        base_output_dir = f"../res/{args.seed}/{model_alias}"
        output_dir = os.path.join(base_output_dir, f"Fold{fold_idx + 1}", run_name)
        training_args = TrainingArguments(
            output_dir=output_dir,
            data_seed=args.seed,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.accum_steps,
            num_train_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            lr_scheduler_type=args.scheduler_type,
            optim=args.optimizer,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            logging_steps=15,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            bf16=bf16_available,
            fp16=not bf16_available,
            disable_tqdm=False,
            full_determinism=True,
            remove_unused_columns=False,
            load_best_model_at_end=True,
            metric_for_best_model="rmse",
            greater_is_better=False,
            run_name=run_name,
            label_names=["labels"],
            report_to="wandb",
        )

        # Initialize the Trainer with datasets, metrics, and an early stopping callback
        # compute_metrics = create_compute_metrics(train_mean, train_std)
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stopping_patience,
                    early_stopping_threshold=args.early_stopping_threshold,
                )
            ],
        )

        # Train the model with early stopping based on evaluation metrics
        trainer.train()

        # Use FP32 for final regression evaluation
        trainer.model.to(torch.float32)

        # Run evaluation and automatically log metrics to W&B
        eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)
        wandb.log({f"fold/{key}": value for key, value in eval_metrics.items()})

        # Save the final best model
        best_model_dir = training_args.output_dir
        best_model_dirs.append(best_model_dir)
        trainer.save_model(best_model_dir)
        tokenizer.save_pretrained(best_model_dir)

        # Remove all intermediate training checkpoints
        checkpoints = Path(best_model_dir).glob("checkpoint-*")
        for checkpoint in checkpoints:
            shutil.rmtree(checkpoint, ignore_errors=True)

        # Store test metrics for this fold
        fold_results.append(eval_metrics)

        # Safely end W&B session
        wandb.finish()

        # Memory clean-up
        del model
        del trainer
        torch.cuda.empty_cache()

    # Aggregate metrics from cross-validation results and save them to a JSON file
    result_path = os.path.join(base_output_dir, "result.json")
    save_cv_results(fold_results=fold_results, result_path=result_path)


if __name__ == "__main__":
    args = parse_args()
    main(args)
