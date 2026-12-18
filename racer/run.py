from scipy.io import arff
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from AcceleRACER import *

accuracy_list = []
f1_list = []
balanced_acc_list = []
number_list = []

training_time_list = []
prediction_time_list = []
total_time_list = []


def racer(file_path,
          n_splits=2,
          random_state=42,
          shuffle=True):

    accuracy = 0.0
    f1 = 0.0
    balanced_acc = 0.0
    numOfRules = 0

    training_time = 0.0
    prediction_time = 0.0
    total_time = 0.0
    # ============================
    # خواندن دیتاست
    # ============================
    data, metadata = arff.loadarff(file_path)
    df = pd.DataFrame(data)
    dataTypes = list(metadata.types())

    # Column to remove (e.g., 'txId')
    drop_col = "txId , time_step"

    if drop_col in df.columns:
        drop_idx = list(df.columns).index(drop_col)
        df = df.drop(columns=[drop_col])
        dataTypes.pop(drop_idx)

    # Optional: decode byte strings if scipy loads nominal/string ARFF attributes as bytes
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(
           lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
        )

    dataSet = df.values
    # ============================
    # پیش پردازش
    # ============================
    preprocessor = RACERPreprocesser()
    X, y = preprocessor.fit_transform(dataSet, dataTypes)

    if y.ndim > 1 and y.shape[1] > 1:
        y_labels = np.argmax(y, axis=1)
    else:
        y_labels = y.ravel()

    # ============================
    # ساخت Foldها
    # ============================
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state
    )

    # ============================
    # Cross Validation
    # ============================
    for fold_idx, (train_idx, test_idx) in enumerate(
            skf.split(X, y_labels), start=1):

        print(f"Fold {fold_idx}/{n_splits}")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # ============================
        # ساخت مدل
        # ============================
        racer = RACER(
            alpha=0.95,
            gamma=0.6,
            suppress_warnings=True
        )

        # آموزش
        racer.fit(X_train, y_train)
        racer.reduceRules()

        # ============================
        # ارزیابی
        # ============================
        acc = racer.score(X_test, y_test)

        f1_score = racer.f1Score(
            X_test,
            y_test,
            average="macro"
        )

        bal_acc = racer.balancedAccuracy(
            X_test,
            y_test
        )

        rules = racer.getNumOfRules()

        times = racer.getExecutionTime()

        # ============================
        # ذخیره نتایج
        # ============================
        accuracy_list.append(round(acc, 4))
        f1_list.append(round(f1_score, 4))
        balanced_acc_list.append(round(bal_acc, 4))
        number_list.append(rules)

        training_time_list.append(round(times["training_time"], 4))
        prediction_time_list.append(round(times["prediction_time"], 4))
        total_time_list.append(round(times["total_time"], 4))

        accuracy += acc
        f1 += f1_score
        balanced_acc += bal_acc
        numOfRules += rules

        training_time += times["training_time"]
        prediction_time += times["prediction_time"]
        total_time += times["total_time"]

        print(f"Accuracy          : {acc:.4f}")
        print(f"F1 Score          : {f1_score:.4f}")
        print(f"Balanced Accuracy : {bal_acc:.4f}")
        print(f"Number of Rules   : {rules}")

        print(f"Training Time     : {times['training_time']:.4f} sec")
        print(f"Prediction Time   : {times['prediction_time']:.4f} sec")
        print(f"Total Time        : {times['total_time']:.4f} sec")

        print("-" * 40)

    # ============================
    # نتایج نهایی
    # ============================

    print("\nAccuracy per Fold")
    print(accuracy_list)

    print("\nF1 per Fold")
    print(f1_list)

    print("\nBalanced Accuracy per Fold")
    print(balanced_acc_list)

    print("\nRules per Fold")
    print(number_list)

    print("\nTraining Time per Fold")
    print(training_time_list)

    print("\nPrediction Time per Fold")
    print(prediction_time_list)

    print("\nTotal Time per Fold")
    print(total_time_list)

    print("\n##############################")
    print("Final Result")
    print("##############################")

    print(f"Average Accuracy          : {(accuracy / n_splits) * 100:.2f}%")
    print(f"Average F1 Score          : {f1 / n_splits:.4f}")
    print(f"Average Balanced Accuracy : {balanced_acc / n_splits:.4f}")
    print(f"Average Rules             : {numOfRules / n_splits:.2f}")

    print(f"Average Training Time     : {training_time / n_splits:.4f} sec")
    print(f"Average Prediction Time   : {prediction_time / n_splits:.4f} sec")
    print(f"Average Total Time        : {total_time / n_splits:.4f} sec")


# ============================
# Dataset
# ============================

dbName = "movement_libras"
filePath = fr"datasets\elliptic\elliptic_txs_labeled.arff"

racer(filePath)