import os
import sys

# Get parent folder path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Append to sys.path
sys.path.append(parent_dir)

from torch.utils.data import Dataset

import pandas as pd

import unicodedata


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

        if self.template_type == "BA":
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
    def __init__(self, df, template_type, tokenizer):
        self.df = df.reset_index(drop=True)
        self.template_type = template_type
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if self.template_type == "BA":
            sep = f" {self.tokenizer.sep_token} "

            source = row["source"]
            context = row["context"]
            clue = row["clue"]
            target = row["target"]

            prompt = sep.join([source, context, clue, target])
        else:
            prompt = (
                f"Spanish context: {row['context']}\n"
                f"Spanish word: {row['source']}\n"
                f"English translation: {row['target']}\n"
                f"Meaning clue: {row['clue']} ({row['pos']})"
            )

        return {"text": prompt, "label": row["score"]}


# Custom dataset for BEA Shared Task
class KVLTestDataset(Dataset):
    def __init__(self, df, template_type, tokenizer):
        self.df = df.reset_index(drop=True)
        self.template_type = template_type
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if self.template_type == "BA":
            sep = f" {self.tokenizer.sep_token} "

            source = row["source"]
            context = row["context"]
            clue = row["clue"]
            target = row["target"]

            prompt = sep.join([source, context, clue, target])
        else:
            prompt = (
                f"Spanish context: {row['context']}\n"
                f"Spanish word: {row['source']}\n"
                f"English translation: {row['target']}\n"
                f"Meaning clue: {row['clue']} ({row['pos']})"
            )

        return {"text": prompt}


# Normalize a string to Unicode NFC form
def norm_nfc(str):
    return unicodedata.normalize("NFC", str)


# Function to re-define given training data
def load_data(data_path):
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

    # Reorder DataFrame's columns
    new_columns = ["item_id", "target", "pos", "clue", "source", "context", "score"]
    kvl_shared_task_df = kvl_shared_task_df[new_columns]

    return kvl_shared_task_df


# Function to re-define given training data
def load_test_data(data_path):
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

    # Reorder DataFrame's columns
    new_columns = ["item_id", "target", "pos", "clue", "source", "context"]
    kvl_shared_task_df = kvl_shared_task_df[new_columns]

    return kvl_shared_task_df


if __name__ == "__main__":
    # Local vars
    train_dataset = "kvl_shared_task_es_train.csv"
    dev_dataset = "kvl_shared_task_es_dev.csv"
    train_path = f"{parent_dir}/data/train/es/{train_dataset}"
    dev_path = f"{parent_dir}/data/dev/es/{dev_dataset}"

    # Load KVL shared task data
    kvl_shared_task_train_df = load_data(data_path=train_path)
    kvl_shared_task_dev_df = load_data(data_path=dev_path)

    # Print sample
    print(kvl_shared_task_train_df.iloc[0])
    print(kvl_shared_task_dev_df.iloc[0])
