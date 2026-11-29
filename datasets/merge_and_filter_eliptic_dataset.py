from pathlib import Path
import pandas as pd

# 1. Point to your dataset folder
data_dir = Path("./datasets/elliptic")

features_path = data_dir / "elliptic_txs_features.csv"
classes_path = data_dir / "elliptic_txs_classes.csv"
edges_path = data_dir / "elliptic_txs_edgelist.csv"

# 2. Load features (no header) and assign column names
features_df = pd.read_csv(features_path, header=None)
feature_cols = ["txId", "time_step"] + [
    f"feature_{i}" for i in range(1, features_df.shape[1] - 1)
]
features_df.columns = feature_cols

# 3. Load classes and filter out 'unknown' / missing labels
classes_df = pd.read_csv(classes_path)
classes_df["class"] = classes_df["class"].astype(str).str.strip()

labeled_classes_df = classes_df[
    classes_df["class"].isin(["1", "2"])
].copy()

# Optional: add a readable label column while keeping the original 'class' code
label_map = {"1": "illicit", "2": "licit"}
labeled_classes_df["label"] = labeled_classes_df["class"].map(label_map)

# 4. Inner merge keeps only transactions present in both features and labeled classes
merged_labeled_df = pd.merge(
    features_df,
    labeled_classes_df[["txId", "class", "label"]],
    on="txId",
    how="inner",
)

print("Total feature rows:", len(features_df))
print("Labeled transactions:", len(merged_labeled_df))
print(merged_labeled_df["label"].value_counts())

# 5. Save the result to a new CSV file
output_path = data_dir / "elliptic_txs_labeled.csv"
merged_labeled_df.to_csv(output_path, index=False)
print(f"Saved merged labeled transactions to: {output_path}")