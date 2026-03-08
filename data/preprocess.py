from pathlib import Path

import pandas as pd


# Merge language-specific KVL csv files into a single csv file
def merge_kvl_csv_files(base_dir):
    # Convert the input base directory string into a Path object
    base_path = Path(base_dir)

    # Define the list of csv file paths for each language
    csv_files = [
        base_path / "cn" / f"kvl_shared_task_cn_{base_path}.csv",
        base_path / "de" / f"kvl_shared_task_de_{base_path}.csv",
        base_path / "es" / f"kvl_shared_task_es_{base_path}.csv",
    ]

    # Read each CSV file into a pandas DataFrame
    df_list = [pd.read_csv(csv_file) for csv_file in csv_files]

    # Concatenate all DataFrames into a single DataFrame
    merged_df = pd.concat(df_list, axis=0, ignore_index=True)

    # Save the merged DataFrame as a new csv file
    merged_df.to_csv(f"kvl_shared_task_{base_path}.csv", index=False)


if __name__ == "__main__":
    # Define base directory
    base_dir = "train"
    # Data preprocessing
    merge_kvl_csv_files(base_dir=base_dir)
