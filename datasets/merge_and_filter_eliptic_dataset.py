from pathlib import Path
import pandas as pd

# 1. Point to your dataset folder
data_dir = Path("./datasets/elliptic")
features_path = data_dir / "elliptic_txs_features.csv"
classes_path = data_dir / "elliptic_txs_classes.csv"

# 2. Load features (no header) and assign column names
features_df = pd.read_csv(features_path, header=None)
feature_cols = ["txId", "time_step"] + [
    f"feature_{i}" for i in range(1, features_df.shape[1] - 1)
]
features_df.columns = feature_cols

# 3. Load classes and keep only rows with '1' or '2' (no label mapping)
classes_df = pd.read_csv(classes_path)
classes_df["class"] = classes_df["class"].astype(str).str.strip()
labeled_classes_df = classes_df[classes_df["class"].isin(["1", "2"])][
    ["txId", "class"]
]

# 4. Merge features with labeled classes
merged_labeled_df = pd.merge(
    features_df,
    labeled_classes_df,
    on="txId",
    how="inner",
)

# 5. Export to .arff format (Weka)
output_arff = data_dir / "elliptic_txs_labeled.arff"

with open(output_arff, "w", encoding="utf-8") as f:
  f.write("@relation elliptic_bitcoin_labeled\n\n")

  # Define attributes: numeric for txId, time_step, and all features; nominal {1,2} for class
  for col in merged_labeled_df.columns:
    if col == "class":
      f.write("@attribute class {1,2}\n")
    else:
      f.write(f"@attribute {col} numeric\n")

  f.write("\n@data\n")
  merged_labeled_df.to_csv(f, header=False, index=False, lineterminator="\n")

print(f"Saved {len(merged_labeled_df)} labeled records to: {output_arff}")