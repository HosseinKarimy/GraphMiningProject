import os
import numpy as np
import pandas as pd
import torch
import dgl
from scipy.io import arff


def load_arff_df(filepath: str) -> pd.DataFrame:
    """Load an ARFF file and convert it into a clean pandas DataFrame."""
    raw_data, _ = arff.loadarff(filepath)
    df = pd.DataFrame(raw_data)

    for col in df.columns:
        if df[col].dtype == object:
            decoded = df[col].apply(
                lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
            )
            numeric_col = pd.to_numeric(decoded, errors="coerce")
            if numeric_col.notna().sum() == decoded.notna().sum():
                df[col] = numeric_col
            else:
                df[col] = decoded

    return df


def extract_split_tx_ids(
    train1_path: str,
    train2_path: str,
    test_path: str,
):
    """Extract ordered unique train and test txId lists from split ARFF files."""
    df_train1 = load_arff_df(train1_path)
    df_train2 = load_arff_df(train2_path)
    df_test = load_arff_df(test_path)

    train_ids = (
        pd.concat(
            [df_train1["txId"], df_train2["txId"]],
            ignore_index=True,
        )
        .astype(np.int64)
        .drop_duplicates()
        .tolist()
    )

    test_ids = (
        df_test["txId"]
        .astype(np.int64)
        .drop_duplicates()
        .tolist()
    )

    train_set = set(train_ids)
    test_ids = [tid for tid in test_ids if tid not in train_set]

    return train_ids, test_ids


def load_raw_elliptic_features(features_csv_path: str) -> pd.DataFrame:
    """
    Load raw Elliptic features CSV.
    Handles both headerless and headered elliptic_txs_features.csv formats.
    """
    peek_df = pd.read_csv(features_csv_path, nrows=1)
    first_col = str(peek_df.columns[0])

    if first_col.strip().lower() == "txid":
        feat_df = pd.read_csv(features_csv_path)
        tx_col = feat_df.columns[0]
        feat_df = feat_df.rename(columns={tx_col: "txId"})
    else:
        raw_feat = pd.read_csv(features_csv_path, header=None)
        num_cols = raw_feat.shape[1]
        col_names = ["txId", "time_step"] + [f"feat_{i}" for i in range(1, num_cols - 1)]
        raw_feat.columns = col_names
        feat_df = raw_feat

    feat_df["txId"] = pd.to_numeric(feat_df["txId"], errors="coerce").astype(np.int64)
    feat_df = feat_df.drop_duplicates(subset=["txId"], keep="first").reset_index(drop=True)
    return feat_df


def load_raw_elliptic_classes(classes_csv_path: str) -> pd.DataFrame:
    """Load raw Elliptic classes CSV with columns txId and class."""
    classes_df = pd.read_csv(classes_csv_path)
    cls_tx_col = classes_df.columns[0]
    cls_label_col = classes_df.columns[1]
    classes_df = classes_df.rename(columns={cls_tx_col: "txId", cls_label_col: "class"})
    classes_df["txId"] = pd.to_numeric(classes_df["txId"], errors="coerce").astype(np.int64)

    if classes_df["class"].dtype == object:
        classes_df["class"] = classes_df["class"].apply(
            lambda x: x.decode("utf-8").strip() if isinstance(x, bytes) else str(x).strip()
        )

    classes_df = classes_df.drop_duplicates(subset=["txId"], keep="first").reset_index(drop=True)
    return classes_df


def load_raw_elliptic_nodes(
    features_csv_path: str,
    classes_csv_path: str,
) -> pd.DataFrame:
    """Load raw Elliptic features and classes CSV files and merge them on txId."""
    feat_df = load_raw_elliptic_features(features_csv_path)
    classes_df = load_raw_elliptic_classes(classes_csv_path)
    merged_df = pd.merge(feat_df, classes_df[["txId", "class"]], on="txId", how="inner")
    merged_df = merged_df.drop_duplicates(subset=["txId"], keep="first").reset_index(drop=True)
    return merged_df


def encode_labels_to_binary(raw_labels_series: pd.Series) -> np.ndarray:
    """Map Elliptic class labels ('1'/'2' or 1/2 or 0/1) to contiguous integer labels."""
    cleaned = raw_labels_series.apply(
        lambda x: x.decode("utf-8").strip() if isinstance(x, bytes) else x
    )
    numeric = pd.to_numeric(cleaned, errors="coerce")

    if numeric.notna().all():
        vals = numeric.to_numpy()
        unique_vals = sorted(np.unique(vals))
        if set(unique_vals) == {1.0, 2.0}:
            return (vals - 1.0).astype(np.int64)
        if set(unique_vals) == {0.0, 1.0}:
            return vals.astype(np.int64)
        mapping = {v: i for i, v in enumerate(unique_vals)}
        return np.array([mapping[v] for v in vals], dtype=np.int64)

    str_vals = cleaned.astype(str).tolist()
    unique_str = sorted(set(str_vals))
    if set(unique_str) == {"1", "2"}:
        return np.array([0 if v == "1" else 1 for v in str_vals], dtype=np.int64)
    mapping = {v: i for i, v in enumerate(unique_str)}
    return np.array([mapping[v] for v in str_vals], dtype=np.int64)


def find_unlabeled_neighbors(
    labeled_tx_ids,
    edges_csv_path: str,
    raw_classes_csv_path: str = None,
    direction: str = "both",
):
    """
    Find neighbor txIds connected to labeled_tx_ids that are not already in labeled_tx_ids
    (and, when raw_classes_csv_path is provided, have a non-1/non-2 / 'unknown' class).
    direction: 'in', 'out', or 'both'.
    """
    labeled_set = set(int(x) for x in labeled_tx_ids)
    edges_df = pd.read_csv(edges_csv_path)
    src_col, dst_col = edges_df.columns[0], edges_df.columns[1]

    src_arr = pd.to_numeric(edges_df[src_col], errors="coerce").dropna().astype(np.int64).to_numpy()
    dst_arr = pd.to_numeric(edges_df[dst_col], errors="coerce").dropna().astype(np.int64).to_numpy()
    min_len = min(len(src_arr), len(dst_arr))
    src_arr = src_arr[:min_len]
    dst_arr = dst_arr[:min_len]

    candidate_neighbors = []
    seen = set()

    for u, v in zip(src_arr.tolist(), dst_arr.tolist()):
        # Incoming edge to a labeled node: u -> v (v is labeled, u is neighbor)
        if direction in ("in", "both") and v in labeled_set and u not in labeled_set and u not in seen:
            seen.add(u)
            candidate_neighbors.append(u)
        # Outgoing edge from a labeled node: u -> v (u is labeled, v is neighbor)
        if direction in ("out", "both") and u in labeled_set and v not in labeled_set and v not in seen:
            seen.add(v)
            candidate_neighbors.append(v)

    if raw_classes_csv_path and os.path.exists(raw_classes_csv_path):
        cls_df = load_raw_elliptic_classes(raw_classes_csv_path)
        cls_map = dict(zip(cls_df["txId"].tolist(), cls_df["class"].astype(str).tolist()))
        filtered = []
        for tid in candidate_neighbors:
            lbl = cls_map.get(tid, "unknown").strip().lower()
            if lbl not in ("1", "2", "0"):
                filtered.append(tid)
        return filtered

    return candidate_neighbors


def build_elliptic_dgl_graph(
    edges_csv_path: str,
    mode: str = "splited",
    train1_path: str = None,
    train2_path: str = None,
    test_path: str = None,
    raw_features_csv_path: str = None,
    raw_classes_csv_path: str = None,
    include_unlabeled_neighbors: bool = False,
    neighbor_direction: str = "both",
    unlabeled_label_value: int = 2,
    add_self_loop: bool = True,
):
    """
    Build a DGLGraph for Elliptic under one of two modes:
      - mode="splited": Use pre-split train1/train2/test ARFF files directly.
      - mode="raw": Extract train/test txIds from split ARFF files, then load node features
        and classes from original raw Elliptic CSV files using those txIds.

    Optionally appends unlabeled neighboring nodes (with train_mask=False and test_mask=False)
    when include_unlabeled_neighbors=True.
    """
    if mode == "splited":
        if not (train1_path and train2_path and test_path):
            raise ValueError("train1_path, train2_path, and test_path are required for mode='splited'.")

        df_train1 = load_arff_df(train1_path)
        df_train2 = load_arff_df(train2_path)
        df_test = load_arff_df(test_path)

        df_train = pd.concat([df_train1, df_train2], ignore_index=True).copy()
        df_train["txId"] = df_train["txId"].astype(np.int64)
        df_train["split"] = "train"

        df_test = df_test.copy()
        df_test["txId"] = df_test["txId"].astype(np.int64)
        df_test["split"] = "test"

        df_nodes = pd.concat([df_train, df_test], ignore_index=True).copy()

        if df_nodes["txId"].duplicated().any():
            print("Warning: Duplicate txId entries found; keeping the first occurrence.")
            df_nodes = (
                df_nodes.drop_duplicates(subset=["txId"], keep="first")
                .reset_index(drop=True)
                .copy()
            )

        feature_cols = [c for c in df_nodes.columns if c not in ("txId", "class", "split")]
        feat_np = df_nodes[feature_cols].to_numpy(dtype=np.float32)
        label_np = encode_labels_to_binary(df_nodes["class"])
        train_mask_np = (df_nodes["split"] == "train").to_numpy(dtype=bool)
        test_mask_np = (df_nodes["split"] == "test").to_numpy(dtype=bool)

    elif mode == "raw":
        if not (train1_path and train2_path and test_path):
            raise ValueError(
                "train1_path, train2_path, and test_path are required to extract train/test txIds."
            )
        if not (raw_features_csv_path and raw_classes_csv_path):
            raise ValueError(
                "raw_features_csv_path and raw_classes_csv_path are required for mode='raw'."
            )

        train_ids, test_ids = extract_split_tx_ids(train1_path, train2_path, test_path)

        raw_df = load_raw_elliptic_nodes(raw_features_csv_path, raw_classes_csv_path)
        raw_by_tx = raw_df.set_index("txId")

        missing_train = [tid for tid in train_ids if tid not in raw_by_tx.index]
        missing_test = [tid for tid in test_ids if tid not in raw_by_tx.index]
        if missing_train:
            print(f"Warning: {len(missing_train)} train txIds were not found in raw dataset.")
        if missing_test:
            print(f"Warning: {len(missing_test)} test txIds were not found in raw dataset.")

        present_train_ids = [tid for tid in train_ids if tid in raw_by_tx.index]
        present_test_ids = [tid for tid in test_ids if tid in raw_by_tx.index]
        ordered_ids = present_train_ids + present_test_ids

        df_nodes = raw_by_tx.loc[ordered_ids].reset_index().copy()
        split_labels = ["train"] * len(present_train_ids) + ["test"] * len(present_test_ids)
        df_nodes["split"] = split_labels

        feature_cols = [c for c in df_nodes.columns if c not in ("txId", "class", "split")]
        feat_np = df_nodes[feature_cols].to_numpy(dtype=np.float32)
        label_np = encode_labels_to_binary(df_nodes["class"])
        train_mask_np = (df_nodes["split"] == "train").to_numpy(dtype=bool)
        test_mask_np = (df_nodes["split"] == "test").to_numpy(dtype=bool)

    else:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'splited' or 'raw'.")

    # Optionally append unlabeled neighbor nodes without including them in train/test masks
    if include_unlabeled_neighbors:
        labeled_tx_ids = df_nodes["txId"].astype(np.int64).tolist()
        unlabeled_ids = find_unlabeled_neighbors(
            labeled_tx_ids=labeled_tx_ids,
            edges_csv_path=edges_csv_path,
            raw_classes_csv_path=raw_classes_csv_path,
            direction=neighbor_direction,
        )

        if unlabeled_ids:
            num_feat_cols = feat_np.shape[1]
            unlabeled_feat_rows = np.zeros((len(unlabeled_ids), num_feat_cols), dtype=np.float32)

            if raw_features_csv_path and os.path.exists(raw_features_csv_path):
                raw_feat_df = load_raw_elliptic_features(raw_features_csv_path).set_index("txId")
                raw_feat_cols = [c for c in raw_feat_df.columns if c != "txId"]
                common_cols = [c for c in feature_cols if c in raw_feat_df.columns]

                if len(common_cols) == num_feat_cols:
                    for i, tid in enumerate(unlabeled_ids):
                        if tid in raw_feat_df.index:
                            unlabeled_feat_rows[i] = raw_feat_df.loc[tid, common_cols].to_numpy(dtype=np.float32)
                elif len(raw_feat_cols) == num_feat_cols:
                    for i, tid in enumerate(unlabeled_ids):
                        if tid in raw_feat_df.index:
                            unlabeled_feat_rows[i] = raw_feat_df.loc[tid, raw_feat_cols].to_numpy(dtype=np.float32)

            unlabeled_df = pd.DataFrame({
                "txId": np.array(unlabeled_ids, dtype=np.int64),
                "class": ["unknown"] * len(unlabeled_ids),
                "split": ["unlabeled"] * len(unlabeled_ids),
            })

            df_nodes = pd.concat([df_nodes[["txId", "class", "split"]], unlabeled_df], ignore_index=True)
            feat_np = np.vstack([feat_np, unlabeled_feat_rows])
            label_np = np.concatenate(
                [label_np, np.full(len(unlabeled_ids), unlabeled_label_value, dtype=np.int64)]
            )
            train_mask_np = np.concatenate(
                [train_mask_np, np.zeros(len(unlabeled_ids), dtype=bool)]
            )
            test_mask_np = np.concatenate(
                [test_mask_np, np.zeros(len(unlabeled_ids), dtype=bool)]
            )
            print(f"Added {len(unlabeled_ids)} unlabeled neighbor nodes (excluded from train/test masks).")
        else:
            print("No additional unlabeled neighbor nodes found.")

    num_nodes = len(df_nodes)

    tx_to_nid = {int(tx_id): idx for idx, tx_id in enumerate(df_nodes["txId"])}
    nid_to_tx = {idx: int(tx_id) for tx_id, idx in tx_to_nid.items()}

    edges_df = pd.read_csv(edges_csv_path)
    src_col, dst_col = edges_df.columns[0], edges_df.columns[1]

    src_nids = []
    dst_nids = []
    for u, v in zip(edges_df[src_col], edges_df[dst_col]):
        u_int, v_int = int(u), int(v)
        if u_int in tx_to_nid and v_int in tx_to_nid:
            src_nids.append(tx_to_nid[u_int])
            dst_nids.append(tx_to_nid[v_int])

    g = dgl.graph(
        (
            torch.tensor(src_nids, dtype=torch.int64),
            torch.tensor(dst_nids, dtype=torch.int64),
        ),
        num_nodes=num_nodes,
    )

    if add_self_loop:
        g = dgl.add_self_loop(g)

    g.ndata["feat"] = torch.tensor(feat_np, dtype=torch.float32)
    g.ndata["label"] = torch.tensor(label_np, dtype=torch.int64)
    g.ndata["train_mask"] = torch.tensor(train_mask_np, dtype=torch.bool)
    g.ndata["test_mask"] = torch.tensor(test_mask_np, dtype=torch.bool)

    return g, tx_to_nid, nid_to_tx, feature_cols


if __name__ == "__main__":
    split_dir = "./datasets/elliptic-splited"
    raw_dir = "./datasets/elliptic"

    g_raw_with_unlabeled, _, _, _ = build_elliptic_dgl_graph(
        edges_csv_path=os.path.join(raw_dir, "elliptic_txs_edgelist.csv"),
        mode="raw",
        train1_path=os.path.join(split_dir, "elliptic_txs_labeled_train1.arff"),
        train2_path=os.path.join(split_dir, "elliptic_txs_labeled_train2.arff"),
        test_path=os.path.join(split_dir, "elliptic_txs_labeled_test.arff"),
        raw_features_csv_path=os.path.join(raw_dir, "elliptic_txs_features.csv"),
        raw_classes_csv_path=os.path.join(raw_dir, "elliptic_txs_classes.csv"),
        include_unlabeled_neighbors=False,
        neighbor_direction="both",
        unlabeled_label_value=2,
        add_self_loop=True,
    )

    print(g_raw_with_unlabeled)
    print("Total nodes:", g_raw_with_unlabeled.num_nodes())
    print("Train nodes:", int(g_raw_with_unlabeled.ndata["train_mask"].sum()))
    print("Test nodes:", int(g_raw_with_unlabeled.ndata["test_mask"].sum()))
    print("Unique labels:", torch.unique(g_raw_with_unlabeled.ndata["label"]).tolist())