import os
import sys
from pathlib import Path

# Get parent folder path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Append to sys.path
sys.path.append(parent_dir)

from torch.utils.data import Dataset

import pandas as pd

import unicodedata


STAGE1_MARKER_TOKENS = {
    "context": "[CTX]",
    "source": "[SRC]",
    "target": "[TGT]",
    "target_start": "[TGT_WORD]",
    "target_end": "[/TGT_WORD]",
    "clue": "[CLUE]",
    "pos": "[POS]",
}


COMMON_PREDICTION_MERGE_COLUMNS = [
    "row_id",
    "id",
    "en_target_word",
    "en_target_pos",
    "en_target_clue",
    "L1_source_word",
    "L1_context",
]


# Spanish dataset for BEA Shared Task
class SpanishDataset(Dataset):
    def __init__(self, df, template_type, tokenizer):
        self.df = df.reset_index(drop=True)
        self.template_type = template_type
        self.tokenizer = tokenizer
        self.cols = ["source", "context", "clue", "target"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if self.template_type == "basic":
            prompt = f" {self.tokenizer.sep_token} ".join(row[col] for col in self.cols)
        else:
            src = row["source"].upper()
            tgt = row["target"]
            clu = row["clue"]
            ctx = row["context"]
            prompt = f"{src} -> {tgt} | {clu} {self.tokenizer.sep_token} CONTEXT: {ctx}"

        return {"text": prompt, "label": row["score"]}


# Custom dataset for BEA Shared Task
class KVLDataset(Dataset):
    def __init__(
        self,
        df,
        input_format="plain",
        sample_weights=None,
        bin_labels=None,
    ):
        self.df = df.reset_index(drop=True)
        self.input_format = input_format
        self.sample_weights = sample_weights
        self.bin_labels = bin_labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        item = {
            "text": format_kvl_prompt(row, input_format=self.input_format),
            "label": row["score"],
        }

        if self.sample_weights is not None:
            item["sample_weight"] = float(self.sample_weights[idx])
        if self.bin_labels is not None:
            item["bin_label"] = int(self.bin_labels[idx])

        return item


def get_stage1_special_tokens(input_format="plain", add_marker_tokens=True):
    if input_format != "marker" or not add_marker_tokens:
        return []
    return list(STAGE1_MARKER_TOKENS.values())


def format_kvl_prompt(row, input_format="plain"):
    if input_format == "marker":
        return (
            f"{STAGE1_MARKER_TOKENS['context']} {row['context']}\n"
            f"{STAGE1_MARKER_TOKENS['source']} {row['source']}\n"
            f"{STAGE1_MARKER_TOKENS['target']} "
            f"{STAGE1_MARKER_TOKENS['target_start']} {row['target']} {STAGE1_MARKER_TOKENS['target_end']}\n"
            f"{STAGE1_MARKER_TOKENS['clue']} {row['clue']}\n"
            f"{STAGE1_MARKER_TOKENS['pos']} {row['pos']}"
        )

    return (
        f"Spanish context: {row['context']}\n"
        f"Spanish word: {row['source']}\n"
        f"English translation: {row['target']}\n"
        f"Meaning clue: {row['clue']} ({row['pos']})"
    )


# Normalize a string to Unicode NFC form
def norm_nfc(str):
    return unicodedata.normalize("NFC", str)


# Resolve dataset path from a known split/lang structure
def resolve_dataset_path(dataset_name, split="train", lang="es"):
    dataset_path = Path(dataset_name)
    if dataset_path.is_absolute() or dataset_path.exists():
        return str(dataset_path.resolve())

    return str((Path(parent_dir) / "data" / split / lang / dataset_name).resolve())


# Load raw dataframe with normalized helper columns
def load_raw_data(data_path):
    # Load csv file
    kvl_shared_task_df = pd.read_csv(data_path)

    # Data transformation
    kvl_shared_task_df["target"] = kvl_shared_task_df["en_target_word"].str.strip()
    kvl_shared_task_df["pos"] = (
        kvl_shared_task_df["en_target_pos"].str.strip().str.lower()
    )
    kvl_shared_task_df["clue"] = (
        kvl_shared_task_df["en_target_clue"].str.strip().str.lower()
    )
    kvl_shared_task_df["source"] = (
        kvl_shared_task_df["L1_source_word"].map(norm_nfc).str.strip()
    )
    kvl_shared_task_df["context"] = (
        kvl_shared_task_df["L1_context"].map(norm_nfc).str.strip()
    )
    kvl_shared_task_df["score"] = kvl_shared_task_df["GLMM_score"].astype(float)

    return kvl_shared_task_df


# Function to re-define given training data
def load_data(data_path):
    kvl_shared_task_df = load_raw_data(data_path)

    # Reorder DataFrame's columns
    new_columns = ["target", "pos", "clue", "source", "context", "score"]
    kvl_shared_task_df = kvl_shared_task_df[new_columns]

    return kvl_shared_task_df


# Attach prediction values to a dataframe
def attach_prediction_column(
    frame,
    pred_path=None,
    pred_column="prediction",
    output_column="base_prediction",
):
    enriched = frame.copy()

    if pred_path is None:
        if pred_column not in enriched.columns:
            raise ValueError(
                f"Prediction column '{pred_column}' was not found in the dataset. "
                "Pass an explicit prediction path or use an existing column name."
            )
        enriched[output_column] = enriched[pred_column].astype(float)
        return enriched

    pred_frame = pd.read_csv(pred_path).copy()
    if pred_column not in pred_frame.columns:
        raise ValueError(
            f"Prediction column '{pred_column}' was not found in prediction file: {pred_path}"
        )

    merge_columns = [
        col
        for col in COMMON_PREDICTION_MERGE_COLUMNS
        if col in enriched.columns and col in pred_frame.columns
    ]

    if merge_columns:
        has_duplicate_keys = enriched.duplicated(merge_columns).any() or pred_frame.duplicated(
            merge_columns
        ).any()
        if not has_duplicate_keys:
            merged = enriched.merge(
                pred_frame[merge_columns + [pred_column]],
                how="left",
                on=merge_columns,
            )
            if merged[pred_column].isna().any() and len(pred_frame) == len(enriched):
                merged[pred_column] = pred_frame[pred_column].to_numpy()
            elif merged[pred_column].isna().any():
                missing_count = int(merged[pred_column].isna().sum())
                merge_key_text = ", ".join(merge_columns)
                raise ValueError(
                    f"Failed to align {missing_count} predictions from {pred_path} using keys: {merge_key_text}"
                )

            merged[output_column] = merged[pred_column].astype(float)
            return merged

    if len(pred_frame) != len(enriched):
        raise ValueError(
            "Prediction file could not be aligned by keys and its row count differs from the dataset."
        )

    enriched[output_column] = pred_frame[pred_column].astype(float).to_numpy()
    return enriched


if __name__ == "__main__":
    # Local vars
    train_dataset = "kvl_shared_task_es_train.csv"
    dev_dataset = "kvl_shared_task_es_dev.csv"
    train_path = f"{parent_dir}/data/train/es/{train_dataset}"
    dev_path = f"{parent_dir}/data/dev/es/{dev_dataset}"

    # Load KVL shared task data
    kvl_shared_task_train_df = load_data(data_path=train_path)
    kvl_shared_task_dev_df = load_data(data_path=dev_path)

    # Define KVL shared task dataset
    kvl_shared_task_train_dataset = KVLDataset(df=kvl_shared_task_train_df)
    kvl_shared_task_dev_dataset = KVLDataset(df=kvl_shared_task_dev_df)

    # Print sample
    print(len(kvl_shared_task_train_dataset))
    print(len(kvl_shared_task_dev_dataset))
    print()
    print(kvl_shared_task_train_dataset[0]["text"])
    print(kvl_shared_task_train_dataset[0]["label"])
    print()
    print(kvl_shared_task_dev_dataset[0]["text"])
    print(kvl_shared_task_dev_dataset[0]["label"])
    print()
