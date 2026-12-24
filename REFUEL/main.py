import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

import models
import utils
from EllipticToDGL import build_elliptic_dgl_graph


def train(g, train_mask, test_mask, rulevector, num_heads, att_nodes, outdim, epochs=1000, lr=1e-2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    g = g.to(device)
    features = g.ndata["feat"].to(device)
    labels = g.ndata["label"].to(device)
    train_mask = train_mask.to(device)
    test_mask = test_mask.to(device)
    rulevector = rulevector.to(device)

    model = models.GATModel(
        g,
        att_dim=rulevector.size(1),
        in_dim=features.size(1),
        hidden_dim=32,
        out_dim=outdim,
        num_heads=num_heads,
        att_nodes=att_nodes,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    t0 = time.time()
    logp = None

    for epoch in range(epochs):
        model.train()
        logits = model(features, rulevector)
        logp = F.log_softmax(logits, dim=1)
        loss = F.nll_loss(logp[train_mask], labels[train_mask])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch == 0 or (epoch + 1) % 200 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                eval_logits = model(features, rulevector)
                eval_logp = F.log_softmax(eval_logits, dim=1)
                pred = eval_logp.argmax(dim=1)
                print(
                    f"Epoch {epoch + 1:04d}/{epochs:04d} | Loss: {loss.item():.4f} | "
                    f"Elapsed: {time.time() - t0:.2f}s"
                )
                print(
                    classification_report(
                        labels[test_mask].cpu().numpy(),
                        pred[test_mask].cpu().numpy(),
                        digits=4,
                        zero_division=1,
                    )
                )

    model.eval()
    with torch.no_grad():
        final_logits = model(features, rulevector)
        final_logp = F.log_softmax(final_logits, dim=1).detach().cpu()

    y_all = labels.detach().cpu().numpy()
    train_idx = train_mask.detach().cpu().numpy()
    test_idx = test_mask.detach().cpu().numpy()

    print("Start Classification with RF")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(final_logp[train_idx].numpy(), y_all[train_idx])
    print("Finished classification")

    y_pred_test = clf.predict(final_logp[test_idx].numpy())
    report_dict = classification_report(
        y_all[test_idx],
        y_pred_test,
        digits=6,
        output_dict=True,
        zero_division=1,
    )
    print("Final RF Test Classification Report:")
    print(
        classification_report(
            y_all[test_idx],
            y_pred_test,
            digits=4,
            zero_division=1,
        )
    )
    return report_dict


def run_refuel_elliptic(
    num_heads=4,
    att_nodes=16,
    outdim=64,
    treedepth=5,
    num_trees=100,
    epochs=1000,
    lr=1e-2,
    results_file="results.txt",
):
    splited_data_dir = "./datasets/elliptic-splited"
    orginal_data_dirr = "./datasets/elliptic"

    g, tx_to_nid, nid_to_tx, feature_cols = build_elliptic_dgl_graph(
        train1_path=os.path.join(splited_data_dir, "elliptic_txs_labeled_train1.arff"),
        train2_path=os.path.join(splited_data_dir, "elliptic_txs_labeled_train2.arff"),
        test_path=os.path.join(splited_data_dir, "elliptic_txs_labeled_test.arff"),
        edges_csv_path=os.path.join(orginal_data_dirr, "elliptic_txs_edgelist.csv"),
        add_self_loop=True,
    )

    features = g.ndata["feat"]
    label = g.ndata["label"]
    train_mask = g.ndata["train_mask"]
    test_mask = g.ndata["test_mask"]

    print(f"Total nodes: {g.num_nodes()} | Total edges: {g.num_edges()}")
    print(f"Train nodes: {int(train_mask.sum())} | Test nodes: {int(test_mask.sum())}")
    print(f"Num features: {features.shape[1]}")

    # 1. Rule Generation (RG) on training nodes only
    decisions, numdecisions = utils.allrules(
        features[train_mask],
        label[train_mask],
        treedepth,
        num_trees,
    )
    print(f"Extracted decisions: {numdecisions}")

    # 2. Rule Selection (RS) via median threshold per feature
    refruleset = utils.rulerefinement(decisions)

    # 3. Build binary rule vector for all nodes
    print("Building rule vectors...")
    rulevector = torch.stack(
        [
            torch.tensor(utils.addsplitnodes(f, refruleset), dtype=torch.float32)
            for f in features
        ]
    )

    # 4. Train GAT + final Random Forest classifier
    fold_metrics = train(
        g=g,
        train_mask=train_mask,
        test_mask=test_mask,
        rulevector=rulevector,
        num_heads=num_heads,
        att_nodes=att_nodes,
        outdim=outdim,
        epochs=epochs,
        lr=lr,
    )

    utils.getClassificationMetrics([fold_metrics], results_file)
    return fold_metrics


if __name__ == "__main__":
    results_file = "results.txt"
    data_dir = "./Data"

    num_trees = 100
    num_heads = 4
    att_nodes = 16
    outdim = 64
    tree_depth = 5

    with open(results_file, "a", encoding="utf-8") as f:
        f.write(
            f"Single Split | Num Heads: {num_heads}, GAT Attention Nodes: {att_nodes}, "
            f"Embedding Dim: {outdim}, Tree Depth: {tree_depth}, #Tree: {num_trees}\n"
        )

    run_refuel_elliptic(
        num_heads=num_heads,
        att_nodes=att_nodes,
        outdim=outdim,
        treedepth=tree_depth,
        num_trees=num_trees,
        epochs=15,
        lr=1e-2,
        results_file=results_file,
    )