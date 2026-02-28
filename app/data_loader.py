import kagglehub
import pandas as pd
from pathlib import Path

# Download the dataset
#path = kagglehub.dataset_download("frankossai/natural-questions-dataset")
#print("Path to dataset files:", path)

base = r"data\frankossai\natural-questions-dataset\versions\1\Natural-Questions-Base.csv"
filtered = r"data\frankossai\natural-questions-dataset\versions\1\Natural-Questions-Filtered.csv"

import pandas as pd
from pathlib import Path


class QADataProcessor:

    def __init__(self, data_path: str, output_path: str = "data/processed_qa.csv"):
        self.data_path = Path(data_path)
        self.output_path = Path(output_path)

    def load_raw_data(self) -> pd.DataFrame:
        df = pd.read_csv(self.data_path)
        print(f"Loaded dataset with {len(df)} rows")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:

        # unify answer column (prefer short answer)
        df["answer"] = df["short_answers"].fillna(df["long_answers"])
        df_clean = df[["question", "answer"]].copy()

        # remove nulls
        df_clean = df_clean.dropna(subset=["question", "answer"])
        # strip whitespace
        df_clean["question"] = df_clean["question"].astype(str).str.strip()
        df_clean["answer"] = df_clean["answer"].astype(str).str.strip()
        # remove empty answers
        df_clean = df_clean[df_clean["answer"].str.len() > 0]

        print("After cleaning:", len(df_clean), "rows")
        print("Average answer length:", df_clean["answer"].str.len().mean())
        print("Max answer length:", df_clean["answer"].str.len().max())

        return df_clean

    def save_processed_data(self, df_clean: pd.DataFrame):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(self.output_path, index=False)
        print(f"Saved processed dataset to {self.output_path}")

    def process(self) -> pd.DataFrame:
        df = self.load_raw_data()
        df_clean = self.clean_data(df)
        self.save_processed_data(df_clean)
        return df_clean
