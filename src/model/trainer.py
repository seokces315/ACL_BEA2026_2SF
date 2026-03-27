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

        # Extract input IDs and attention mask from the encoded batch
        input_ids = encoded_texts["input_ids"]
        attention_mask = encoded_texts["attention_mask"]

        # Convert labels to a float tensor for regression task
        labels = torch.tensor(labels, dtype=torch.float32)

        # Return model inputs in the format expected by HuggingFace Trainer
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    # Return the configured collator function
    return data_collator


# Wrapping class for tokenizer
def build_test_data_collator(tokenizer):
    # Data collator function
    def data_collator(batch):
        # Extract input texts and corresponding labels from the batch
        texts = [item["text"] for item in batch]

        # Tokenize input texts with dynamic padding
        encoded_texts = tokenizer(
            texts,
            padding="longest",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        # Extract input IDs and attention mask from the encoded batch
        input_ids = encoded_texts["input_ids"]
        attention_mask = encoded_texts["attention_mask"]

        # Return model inputs in the format expected by HuggingFace Trainer
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    # Return the configured collator function
    return data_collator


# Wrapping class for tokenizer
def build_mask_added_data_collator(tokenizer):
    # Retrieve the token IDs for the separator token
    sep_id = tokenizer.sep_token_id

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

        # Extract input IDs and attention mask from the encoded batch
        input_ids = encoded_texts["input_ids"]
        attention_mask = encoded_texts["attention_mask"]

        # Obtain batch size and sequence length
        B, L = input_ids.shape

        # Initialize binary masks for each field in the input sequence
        source_mask = torch.zeros((B, L), dtype=torch.float32)
        context_mask = torch.zeros((B, L), dtype=torch.float32)
        clue_mask = torch.zeros((B, L), dtype=torch.float32)
        target_mask = torch.zeros((B, L), dtype=torch.float32)

        # Iterate over each sample in the batch
        for i in range(B):
            # Get the token IDs of the current sample
            row_ids = input_ids[i]

            # Find the positions of all [SEP] tokens in the sequence
            sep_indices = (row_ids == sep_id).nonzero(as_tuple=True)[0]

            # Handle exception
            if len(sep_indices) < 4:
                raise ValueError("Invalid number of [SEP] tokens")

            # Get the first four [SEP] token positions
            s1, s2, s3, s4 = sep_indices[:4]

            # Assign binary masks to mark token spans for source, context, clue and target
            source_mask[i, 1:s1] = 1
            context_mask[i, s1 + 1 : s2] = 1
            clue_mask[i, s2 + 1 : s3] = 1
            target_mask[i, s3 + 1 : s4] = 1

        # Convert attention mask to float for element-wise masking
        attention_mask = attention_mask.float()

        # Apply attention mask to remove padding positions from all field-specific masks
        source_mask = source_mask * attention_mask
        context_mask = context_mask * attention_mask
        clue_mask = clue_mask * attention_mask
        target_mask = target_mask * attention_mask

        # Convert labels to a float tensor for regression task
        labels = torch.tensor(labels, dtype=torch.float32)

        # Return model inputs in the format expected by HuggingFace Trainer
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "source_mask": source_mask,
            "context_mask": context_mask,
            "clue_mask": clue_mask,
            "target_mask": target_mask,
            "labels": labels,
        }

    # Return the configured collator function
    return data_collator


# Function for aggregate predictions from multiple folds
def ensemble_predictions(ensemble_preds):
    # Aggregate ensemble predictions
    final_preds = np.mean(ensemble_preds, axis=0)

    return final_preds
