from argparser import parse_args
from utils import set_seed, supports_bf16
from data import load_data, KVLDataset
from model.model import load_encoder, get_encoder_model
from model.trainer import build_data_collator
from model.metrics import create_compute_metrics

from pathlib import Path

from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
from transformers import AutoModel

from sklearn.model_selection import StratifiedKFold

from safetensors.torch import load_file

from sklearn.metrics import root_mean_squared_error
from scipy.stats import pearsonr

import torch

import wandb

import os

import json

import shutil

import numpy as np
import pandas as pd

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

    # Create discrete bins from the continous score for stratified sampling
    kvl_train_df["score_bin"] = pd.qcut(
        kvl_train_df["score"], q=args.n_bins, labels=False, duplicates="drop"
    )

    # Define train configurations for the KVL fine-tuning experiment
    model_name = args.model_id.split("/")[-1]
    parts = model_name.split("-")
    model_alias = parts[0] if len(parts) == 1 else f"{parts[0]}-{parts[-1]}"
    run_name = f"{args.criterion_type}_{args.pooling_type}_{args.head_type}"

    # Create data collator
    tokenizer, _ = load_encoder(model_id=args.model_id, dtype=dtype)
    data_collator = build_data_collator(tokenizer)

    # Create a 5-fold cross-validator
    kfold = StratifiedKFold(
        n_splits=args.n_splits, shuffle=True, random_state=args.seed
    )

    # Iterate over each fold to obtain training and validation indices
    fold_stats = list()
    best_model_dirs = list()
    fold_results = list()
    for fold_idx, (train_idx, eval_idx) in enumerate(
        kfold.split(kvl_train_df, kvl_train_df["score_bin"])
    ):
        # Use a different random seed for each fold
        set_seed(args.seed + fold_idx)

        # Initialize W%B only with project name
        project_name = f"{args.project_name}_Fold{fold_idx + 1}"
        wandb.init(project=project_name, name=run_name, reinit=True)

        # Split training DataFrame into the current fold's subset
        train_df = kvl_train_df.iloc[train_idx].copy()
        eval_df = kvl_train_df.iloc[eval_idx].copy()

        # Compute normalization statistics from the training set
        train_mean = train_df["score"].mean()
        train_std = train_df["score"].std()
        fold_stats.append((train_mean, train_std))

        # Apply standardization using training statistics
        train_df["score"] = (train_df["score"] - train_mean) / train_std
        eval_df["score"] = (eval_df["score"] - train_mean) / train_std

        # Create dataset object for the current fold
        train_dataset = KVLDataset(df=train_df)
        eval_dataset = KVLDataset(df=eval_df)

        # Load tokenizer and pre-trained encoder
        _, encoder = load_encoder(model_id=args.model_id, dtype=dtype)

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
        base_output_dir = f"../res/{args.seed}/{model_alias}_{run_name}"
        output_dir = os.path.join(base_output_dir, f"fold_{fold_idx + 1}")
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
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            bf16=bf16_available,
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
        compute_metrics = create_compute_metrics(train_mean, train_std)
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

    # Collect RMSE scores from each fold and compute mean RMSE
    rmse_scores = [
        result.get("rmse", result.get("eval_rmse")) for result in fold_results
    ]
    mean_rmse = float(np.mean(rmse_scores))

    # Prepare result dictionary
    results = {"fold_rmse": rmse_scores, "mean_rmse": mean_rmse}

    # Save results to JSON file
    result_path = os.path.join(base_output_dir, "result.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=4)

    # Ensemble evaluation
    preds = list()

    # Iterate over trained fold models
    for fold_idx, best_model_dir in enumerate(best_model_dirs):
        # Retrieve normalization statistics computed from the fold's training data
        train_mean, train_std = fold_stats[fold_idx]

        # Normalize test scores using the training statistics
        test_df = kvl_dev_df.copy()
        test_df["score"] = (test_df["score"] - train_mean) / train_std

        # Prepare the test dataset
        test_dataset = KVLDataset(df=test_df)

        # Load the base encoder from HuggingFace
        encoder = AutoModel.from_pretrained(
            args.model_id, torch_dtype=dtype, device_map={"": 0}, trust_remote_code=True
        )

        # Build the full model by attaching the task-specific head to the encoder
        model = get_encoder_model(
            encoder=encoder,
            criterion_type=args.criterion_type,
            delta=args.delta,
            pooling_type=args.pooling_type,
            head_type=args.head_type,
            r=args.r,
            dropout=args.dropout,
        )

        # Load the trained weights for the current fold
        state_dict = load_file(os.path.join(best_model_dir, "model.safetensors"))
        model.load_state_dict(state_dict)

        # Move model to device and set evaluation mode
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        # Initialize a Trainer for inference
        testing_args = TrainingArguments(
            output_dir="/tmp/hf_trainer",
            per_device_eval_batch_size=args.batch_size,
            bf16=bf16_available,
            disable_tqdm=False,
            remove_unused_columns=False,
            label_names=["labels"],
        )
        trainer = Trainer(model=model, args=testing_args, data_collator=data_collator)

        # Run inference on the test dataset and collect predictions from this fold
        fold_preds = trainer.predict(test_dataset=test_dataset)

        # Extract prediction scores from the model output
        fold_pred = fold_preds.predictions.squeeze()

        # Convert predictions back to the original score scale
        train_mean, train_std = fold_stats[fold_idx]
        fold_pred = fold_pred * train_std + train_mean
        preds.append(fold_pred)

        # Release GPU memory before loading the next fold model
        del model
        del trainer
        torch.cuda.empty_cache()

    # Compute the final prediction by averaging outputs from all folds
    # TODO : Ensemble weights
    ensemble_preds = np.mean(preds, axis=0)

    # Load ground truth labels for evaluation
    labels = kvl_dev_df["score"].values

    # Compute final ensemble RMSE and Pearson correlation
    final_rmse = root_mean_squared_error(labels, ensemble_preds)
    final_p_corr, _ = pearsonr(labels, ensemble_preds)

    # Load existing result.json
    with open(result_path, "r") as f:
        results = json.load(f)

    # Add final ensemble evaluation metrics
    results["final_rmse"] = float(final_rmse)
    results["final_pearson"] = float(final_p_corr)

    # Save updated results
    with open(result_path, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    args = parse_args()
    main(args)
