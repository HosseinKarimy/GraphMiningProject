import os
import pandas as pd
import numpy as np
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


def build_elliptic_dgl_graph(
    train1_path: str,
    train2_path: str,
    test_path: str,
    edges_csv_path: str,
    add_self_loop: bool = True,
):
    """
    Load train1, train2, and test ARFF files, merge train splits, build txId-to-node-id
    mappings, map edges to node indices, and construct a DGLGraph with train/test masks.
    """
    df_train1 = load_arff_df(train1_path)
    df_train2 = load_arff_df(train2_path)
    df_test = load_arff_df(test_path)

    # Concatenate train splits and mark split origin
    df_train = pd.concat([df_train1, df_train2], ignore_index=True).copy()
    df_train["split"] = "train"

    df_test = df_test.copy()
    df_test["split"] = "test"

    # Combine all nodes (train first, then test)
    df_nodes = pd.concat([df_train, df_test], ignore_index=True).copy()

    # Ensure unique txId entries if duplicates exist
    if df_nodes["txId"].duplicated().any():
        print("Warning: Duplicate txId entries found; keeping the first occurrence.")
        df_nodes = (
            df_nodes.drop_duplicates(subset=["txId"], keep="first")
            .reset_index(drop=True)
            .copy()
        )

    num_nodes = len(df_nodes)

    # 1. Map original txId values to contiguous DGL node IDs (0 .. num_nodes - 1)
    tx_to_nid = {int(tx_id): idx for idx, tx_id in enumerate(df_nodes["txId"])}
    nid_to_tx = {idx: int(tx_id) for tx_id, idx in tx_to_nid.items()}

    # 2. Extract node features (all columns except txId, class, and split)
    feature_cols = [c for c in df_nodes.columns if c not in ("txId", "class", "split")]
    feat_np = df_nodes[feature_cols].to_numpy(dtype=np.float32)

    # 3. Map labels to {0, 1} when raw classes are {1, 2}
    raw_labels = df_nodes["class"].to_numpy()
    unique_vals = sorted(pd.unique(raw_labels))
    if set(unique_vals) == {1, 2}:
        label_np = (raw_labels - 1).astype(np.int64)
    elif set(unique_vals) == {0, 1}:
        label_np = raw_labels.astype(np.int64)
    else:
        mapping = {val: i for i, val in enumerate(unique_vals)}
        label_np = np.array([mapping[v] for v in raw_labels], dtype=np.int64)

    # 4. Create train_mask and test_mask
    train_mask_np = (df_nodes["split"] == "train").to_numpy(dtype=bool)
    test_mask_np = (df_nodes["split"] == "test").to_numpy(dtype=bool)

    # 5. Load edges and map txId pairs to DGL node IDs
    edges_df = pd.read_csv(edges_csv_path)
    src_col, dst_col = edges_df.columns[0], edges_df.columns[1]

    src_nids = []
    dst_nids = []
    for u, v in zip(edges_df[src_col], edges_df[dst_col]):
        u_int, v_int = int(u), int(v)
        if u_int in tx_to_nid and v_int in tx_to_nid:
            src_nids.append(tx_to_nid[u_int])
            dst_nids.append(tx_to_nid[v_int])

    # Build directed DGLGraph
    g = dgl.graph(
        (
            torch.tensor(src_nids, dtype=torch.int64),
            torch.tensor(dst_nids, dtype=torch.int64),
        ),
        num_nodes=num_nodes,
    )

    if add_self_loop:
        g = dgl.add_self_loop(g)

    # Attach node features, labels, and masks
    g.ndata["feat"] = torch.tensor(feat_np, dtype=torch.float32)
    g.ndata["label"] = torch.tensor(label_np, dtype=torch.int64)
    g.ndata["train_mask"] = torch.tensor(train_mask_np, dtype=torch.bool)
    g.ndata["test_mask"] = torch.tensor(test_mask_np, dtype=torch.bool)

    return g, tx_to_nid, nid_to_tx, feature_cols


if __name__ == "__main__":
    splited_data_dir = "./datasets/elliptic-splited"
    orginal_data_dirr = "./datasets/elliptic"

    g, tx_to_nid, nid_to_tx, feature_cols = build_elliptic_dgl_graph(
        train1_path=os.path.join(splited_data_dir, "elliptic_txs_labeled_train1.arff"),
        train2_path=os.path.join(splited_data_dir, "elliptic_txs_labeled_train2.arff"),
        test_path=os.path.join(splited_data_dir, "elliptic_txs_labeled_test.arff"),
        edges_csv_path=os.path.join(orginal_data_dirr, "elliptic_txs_edgelist.csv"),
        add_self_loop=True,
    )

    print(g)
    print("Total nodes:", g.num_nodes())
    print("Total edges:", g.num_edges())
    print("Num features:", g.ndata["feat"].shape[1])
    print("Train nodes:", int(g.ndata["train_mask"].sum()))
    print("Test nodes:", int(g.ndata["test_mask"].sum()))