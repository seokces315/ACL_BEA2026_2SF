import os
#os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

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
import numpy as np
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


def get_grandparent_dir():
    current_path = Path(__file__)
    grandparent_dir = current_path.parent.parent
    return grandparent_dir


# Main flow
def main(args):
    """
    Train BEA model with best configuration (cosine_warmup_lr3e5)
    """
    #Set seed for reproducibility
    set_seed(args.seed)
    
    # Choose dtype based on BF16 support
    bf16_available = supports_bf16()
    dtype = torch.bfloat16 if bf16_available else torch.float16

    # Define data paths
    grandparent_path = get_grandparent_dir()
    train_data_path = f"{grandparent_path}/data/train/es/{args.train_dataset}"
    dev_data_path = f"{grandparent_path}/data/dev/es/{args.dev_dataset}"

    # Load data
    kvl_train_df = load_data(data_path=train_data_path)
    kvl_dev_df = load_data(data_path=dev_data_path)

    # Stratified binning
    kvl_train_df["score_bin"] = pd.qcut(
         kvl_train_df["score"], q=args.n_bins, labels=False, duplicates="drop"
    )

    # Extract model alias
    model_name = args.model_id.split("/")[-1]
    model_alias = "mdeberta-base-best"
    run_name = f"{args.criterion_type}_cosine_lr3e5"

    # Create data collator
    tokenizer, _ = load_encoder(model_id=args.model_id)
    data_collator = build_data_collator(tokenizer)

    # Create a 5-fold cross-validator
    kfold = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    # Initialization
    best_model_dirs = list()
    fold_results = list()
    final_dev_dataset = KVLDataset(df=kvl_dev_df, template_type=args.template_type, tokenizer=tokenizer)
    all_fold_preds = []
    fold_rmse_values = []
    
    print("="*100)
    print("BEST CONFIGURATION TRAINING: cosine_warmup_lr3e5")
    print("="*100)
    print(f"Config: Learning Rate: 3e-5 | Warmup Ratio: 0.10 | Scheduler: cosine | Loss: MSE")
    print(f"Expected RMSE: 1.0290 | Expected Pearson: 0.8499")
    print("="*100 + "\n")
    
    for fold_idx, (train_idx, eval_idx) in enumerate(
        kfold.split(kvl_train_df, kvl_train_df["score_bin"])
    ):
        print(f"\n[Fold {fold_idx + 1}/5] Training...")
        
        # Use a different random seed for each fold
        set_seed(args.seed + fold_idx)

        # Initialize W&B
        project_name = f"Fold{fold_idx + 1}_{model_alias}_main_{args.seed}"
        wandb.init(project=project_name, name=run_name, reinit=True)

        # Split training DataFrame
        train_df = kvl_train_df.iloc[train_idx].copy()
        eval_df = kvl_train_df.iloc[eval_idx].copy()

        # Create dataset objects
        train_dataset = KVLDataset(df=train_df, template_type=args.template_type, tokenizer=tokenizer)
        eval_dataset = KVLDataset(df=eval_df, template_type=args.template_type, tokenizer=tokenizer)

        # Load encoder
        _, encoder = load_encoder(model_id=args.model_id)

        # Build downstream model
        model = get_encoder_model(
            encoder=encoder,
            criterion_type="MSE",  # Fixed: MSE is best
            delta=args.delta,
            pooling_type=args.pooling_type,
            head_type=args.head_type,
            r=args.r,
            dropout=args.dropout,
        )

        # Define training arguments with best configuration
        base_output_dir = f"../res/{args.seed}/{model_alias}"
        output_dir = os.path.join(base_output_dir, f"Fold{fold_idx + 1}", run_name)
        training_args = TrainingArguments(
            output_dir=output_dir,
            data_seed=args.seed,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.accum_steps,
            num_train_epochs=args.num_epochs,
            learning_rate=3e-5,  # Best: 3e-5
            lr_scheduler_type="cosine",  # Best: cosine
            optim=args.optimizer,
            weight_decay=args.weight_decay,
            warmup_ratio=0.10,  # Best: 0.10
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

        # Initialize trainer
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

        # Train the model
        trainer.train()

        # Use FP32 for final evaluation
        trainer.model.to(torch.float32)

        # Calibration logic
        raw_preds = trainer.predict(final_dev_dataset).predictions.flatten()
        train_labels = train_df["score"].values
        
        calibrated_preds = (raw_preds - raw_preds.mean()) / (raw_preds.std() + 1e-9)
        calibrated_preds = (calibrated_preds * train_labels.std()) + train_labels.mean()
        all_fold_preds.append(calibrated_preds)

        # Evaluate metrics
        eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)
        wandb.log({f"fold/{key}": value for key, value in eval_metrics.items()})
        
        fold_rmse_values.append(eval_metrics["eval_rmse"])
        fold_results.append(eval_metrics)
        
        print(f"✓ Fold {fold_idx + 1} complete. RMSE: {eval_metrics['eval_rmse']:.4f}")

        # Save model
        best_model_dir = training_args.output_dir
        best_model_dirs.append(best_model_dir)
        trainer.save_model(best_model_dir)
        tokenizer.save_pretrained(best_model_dir)

        # Remove checkpoints
        checkpoints = Path(best_model_dir).glob("checkpoint-*")
        for checkpoint in checkpoints:
            shutil.rmtree(checkpoint, ignore_errors=True)

        wandb.finish()
        del model, trainer
        torch.cuda.empty_cache()

    # Aggregate results from cross-validation
    print("\n" + "="*100)
    print("FINAL ENSEMBLE RESULTS")
    print("="*100)
    
    weights = [1/s for s in fold_rmse_values]
    weights = [w/sum(weights) for w in weights]
    
    ensemble_preds = np.zeros_like(all_fold_preds[0])
    for i in range(len(all_fold_preds)):
        ensemble_preds += all_fold_preds[i] * weights[i]

    # Calculate final metrics
    true_labels = kvl_dev_df["score"].values
    final_rmse = root_mean_squared_error(true_labels, ensemble_preds)
    final_pearson, _ = pearsonr(true_labels, ensemble_preds)

    print(f"\nFold-wise RMSE: {[f'{r:.4f}' for r in fold_rmse_values]}")
    print(f"Ensemble Weights: {[f'{w:.4f}' for w in weights]}")
    print(f"\n>> FINAL ENSEMBLE RMSE: {final_rmse:.4f}")
    print(f">> FINAL ENSEMBLE PEARSON: {final_pearson:.4f}")
    print("="*100 + "\n")

    # Save results
    result_path = os.path.join(base_output_dir, "result_best.json")
    save_cv_results(fold_results=fold_results, result_path=result_path)
    add_final_results(result_path=result_path, rmse=final_rmse, pearson=final_pearson)
    
    return final_rmse, final_pearson


if __name__ == "__main__":
    args = parse_args()
    
    # Override with best configuration
    args.criterion_type = "MSE"
    args.learning_rate = 3e-5
    args.scheduler_type = "cosine"
    args.warmup_ratio = 0.10
    
    final_rmse, final_pearson = main(args)
    
    print("\n" + "="*100)
    print("SUCCESS: Best Configuration Training Complete!")
    print("="*100)
