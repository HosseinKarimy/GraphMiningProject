
from scipy.io import arff
import pandas as pd
import numpy as np
import os

from AcceleRACER import *


# ==================================================
# 1. Save RACER Rules
# ==================================================

def save_rules(model, output_path):

    assert model._has_fit, "Model has not been fitted."

    rules_if = model._final_rules_if
    rules_then = model._final_rules_then
    fitnesses = model._fitnesses

    with open(output_path, "w", encoding="utf-8") as f:

        f.write("RACER FINAL RULES\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Number of Rules: {len(rules_if)}\n\n")

        for i in range(len(rules_if)):

            antecedent = np.array2string(
                rules_if[i].astype(int),
                separator=""
            )

            consequent = np.array2string(
                rules_then[i].astype(int),
                separator=""
            )

            class_label = np.argmax(rules_then[i])
            fitness = fitnesses[i]

            f.write(
                f"Rule {i+1}:\n"
                f"concat(({antecedent} --> {consequent}), "
                f"{fitness:.8f})\n"
                f"Class: {class_label}\n"
                f"Fitness: {fitness:.8f}\n"
            )

            f.write("-" * 70 + "\n")

    print(f"Rules successfully saved to: {output_path}")
    print(f"Total rules saved: {len(rules_if)}")


# ==================================================
# 2. Load ARFF
# ==================================================

def load_arff_file(file_path):

    data, metadata = arff.loadarff(file_path)

    df = pd.DataFrame(data)

    # Convert byte values to string
    for col in df.select_dtypes(include=["object"]).columns:

        df[col] = df[col].apply(
            lambda x: x.decode("utf-8")
            if isinstance(x, bytes) else x
        )

    return df


# ==================================================
# 3. Prepare Train and Test
# ==================================================

def prepare_data(train_df, test_df):

    # First column = ID
    id_column = train_df.columns[0]

    # Last column = Class
    target_column = train_df.columns[-1]

    print("ID column:", id_column)
    print("Class column:", target_column)

    # Check feature columns are identical
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("Train and Test columns do not match!")

    # Remove ID and Class from input features
    X_train_df = train_df.iloc[:, 1:-1].copy()
    X_test_df = test_df.iloc[:, 1:-1].copy()

    # Class labels
    y_train_series = train_df[target_column]
    y_test_series = test_df[target_column]

    # ----------------------------------------------
    # One-Hot Encoding for input features
    # ----------------------------------------------

    combined_X = pd.concat(
        [X_train_df, X_test_df],
        axis=0,
        ignore_index=True
    )

    combined_X = pd.get_dummies(
        combined_X,
        dtype=int
    )

    X_train = combined_X.iloc[:len(X_train_df)].to_numpy()
    X_test = combined_X.iloc[len(X_train_df):].to_numpy()

    # ----------------------------------------------
    # One-Hot Encoding for class labels
    # ----------------------------------------------

    y_train_df = pd.get_dummies(
        y_train_series,
        dtype=int
    )

    y_test_df = pd.get_dummies(
        y_test_series,
        dtype=int
    )

    # Make sure Train and Test have the same class columns
    y_test_df = y_test_df.reindex(
        columns=y_train_df.columns,
        fill_value=0
    )

    y_train = y_train_df.to_numpy()
    y_test = y_test_df.to_numpy()

    return X_train, X_test, y_train, y_test


# ==================================================
# 4. Run RACER
# ==================================================

def run_racer(train_path, test_path):

    db_name = os.path.basename(train_path).replace(
        "_train.arff", ""
    )

    output_dir = os.path.dirname(train_path)

    # ----------------------------------------------
    # Load Train and Test ARFF files
    # ----------------------------------------------

    print("Loading Train dataset...")
    train_df = load_arff_file(train_path)

    print("Loading Test dataset...")
    test_df = load_arff_file(test_path)

    print("Train samples:", len(train_df))
    print("Test samples :", len(test_df))

    # ----------------------------------------------
    # Prepare model input
    # ----------------------------------------------

    X_train, X_test, y_train, y_test = prepare_data(
        train_df,
        test_df
    )

    print("\n========== DATA INFORMATION ==========")

    print("X_train shape:", X_train.shape)
    print("X_test shape :", X_test.shape)
    print("y_train shape:", y_train.shape)
    print("y_test shape :", y_test.shape)

    # ----------------------------------------------
    # Train RACER
    # ----------------------------------------------

    model = RACER(
        alpha=0.98,
        gamma=0.6,
        suppress_warnings=True
    )

    model.fit(X_train, y_train)

    model.reduceRules()

    # ----------------------------------------------
    # Save rules
    # ----------------------------------------------

    rules_path = os.path.join(
        output_dir,
        f"{db_name}_rules.txt"
    )

    save_rules(model, rules_path)

    # ----------------------------------------------
    # Evaluation
    # ----------------------------------------------

    acc = model.score(X_test, y_test)

    f1 = model.f1Score(
        X_test,
        y_test,
        average="macro"
    )

    bal_acc = model.balancedAccuracy(
        X_test,
        y_test
    )

    times = model.getExecutionTime()

    print("\n========== FINAL RESULTS ==========")

    print(f"Accuracy          : {acc:.4f}")
    print(f"F1 Score          : {f1:.4f}")
    print(f"Balanced Accuracy : {bal_acc:.4f}")
    print(f"Number of Rules   : {model.getNumOfRules()}")

    print(f"Training Time     : {times['training_time']:.4f}")
    print(f"Prediction Time   : {times['prediction_time']:.4f}")
    print(f"Total Time        : {times['total_time']:.4f}")


# ==================================================
# 5. Execute
# ==================================================

dbName = "elliptic_txs_labeled"

basePath = r"..\datasets"

trainPath = os.path.join(
    basePath,
    f"{dbName}_train2.arff"
)

testPath = os.path.join(
    basePath,
    f"{dbName}_test.arff"
)

run_racer(trainPath, testPath)
