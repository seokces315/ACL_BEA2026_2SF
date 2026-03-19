import torch

import numpy as np


# Wrapping class for tokenizer
def build_data_collator(tokenizer):
    # Data collator function
    def data_collator(batch):
        # Extract input texts and corresponding labels from the batch
        texts = [item["text"] for item in batch]
        labels = [item["label"] for item in batch]

        # Tokenize input texts with dynamic padding
        encoded_texts = tokenizer(
            texts,
            padding="longest",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        # Convert labels to a float tensor for regression task
        labels = torch.tensor(labels, dtype=torch.float32)

        collated = {
            "input_ids": encoded_texts["input_ids"],
            "attention_mask": encoded_texts["attention_mask"],
            "labels": labels,
        }

        if "sample_weight" in batch[0]:
            collated["sample_weight"] = torch.tensor(
                [item["sample_weight"] for item in batch], dtype=torch.float32
            )
        if "bin_label" in batch[0]:
            collated["bin_labels"] = torch.tensor(
                [item["bin_label"] for item in batch], dtype=torch.long
            )

        # Return model inputs in the format expected by HuggingFace Trainer
        return collated

    # Return the configured collator function
    return data_collator


# Function for aggregate predictions from multiple folds
def ensemble_predictions(ensemble_preds):
    # Aggregate ensemble predictions
    final_preds = np.mean(ensemble_preds, axis=0)

    return final_preds
