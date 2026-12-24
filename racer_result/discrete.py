
import os
import re
import csv
import numpy as np
import pandas as pd

from scipy.io import arff
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. محاسبه Entropy
# --------------------------------------------------

def entropy_from_counts(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()

    if total == 0:
        return 0.0

    probabilities = counts[counts > 0] / total

    return -np.sum(probabilities * np.log2(probabilities))


# --------------------------------------------------
# 2. پیدا کردن بهترین Threshold با Information Gain
# --------------------------------------------------

def find_best_threshold(X, y):
    """
    پیدا کردن بهترین نقطه برش برای یک ویژگی عددی.
    فقط از داده های Train استفاده می شود.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    valid = np.isfinite(X)

    X = X[valid]
    y = y[valid]

    if len(np.unique(X)) < 2:
        return None

    # تبدیل کلاس ها به کد عددی
    _, y_codes = np.unique(y, return_inverse=True)
    classes = np.unique(y_codes)

    # مرتب سازی بر اساس مقادیر ویژگی
    order = np.argsort(X)
    X_sorted = X[order]
    y_sorted = y_codes[order]

    # نقاطی که مقدار ویژگی در آن ها تغییر می کند
    boundaries = np.where(
        X_sorted[:-1] < X_sorted[1:]
    )[0]

    if len(boundaries) == 0:
        return None

    # تعداد کل نمونه های هر کلاس
    total_counts = np.bincount(
        y_sorted,
        minlength=len(classes)
    )

    parent_entropy = entropy_from_counts(total_counts)

    # تعداد تجمعی نمونه های هر کلاس
    cumulative_counts = np.zeros(
        (len(boundaries), len(classes)),
        dtype=int
    )

    for c in classes:
        cumulative = np.cumsum(y_sorted == c)
        cumulative_counts[:, c] = cumulative[boundaries]

    left_counts = cumulative_counts
    right_counts = total_counts - left_counts

    left_sizes = left_counts.sum(axis=1)
    right_sizes = right_counts.sum(axis=1)

    # محاسبه Entropy دو طرف هر Threshold
    left_entropy = np.array([
        entropy_from_counts(counts)
        for counts in left_counts
    ])

    right_entropy = np.array([
        entropy_from_counts(counts)
        for counts in right_counts
    ])

    weighted_entropy = (
        (left_sizes / len(X)) * left_entropy
        +
        (right_sizes / len(X)) * right_entropy
    )

    information_gain = parent_entropy - weighted_entropy

    best_index = np.argmax(information_gain)
    best_boundary = boundaries[best_index]

    threshold = (
        X_sorted[best_boundary]
        +
        (X_sorted[best_boundary + 1] - X_sorted[best_boundary]) / 2
    )

    return threshold


# --------------------------------------------------
# 3. اعمال Threshold روی یک ویژگی
# --------------------------------------------------

def apply_threshold(X, threshold):
    X = np.asarray(X, dtype=float)

    result = np.where(
        X <= threshold,
        "0",
        "1"
    ).astype(object)

    result[~np.isfinite(X)] = "?"

    return result


# --------------------------------------------------
# 4. ذخیره داده ها با حفظ ساختار ARFF اصلی
# --------------------------------------------------

def save_arff_subset(original_path, df, indices, output_path,
                     numeric_columns):

    with open(original_path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    match = re.search(r"(?im)^\s*@data\s*$", content)

    if match is None:
        raise ValueError("ARFF file does not contain @data")

    header = content[:match.start()]

    # تغییر نوع ویژگی های گسسته شده به Nominal
    for col in numeric_columns:
        pattern = (
            r"(?im)^(\s*@attribute\s+)"
            + re.escape(str(col))
            + r"(\s+)(numeric|real|integer)\s*$"
        )

        header, count = re.subn(
            pattern,
            lambda m: m.group(1) + m.group(0).split()[1]
                      + m.group(2) + "{0,1}",
            header
        )

    def format_value(value):

        if pd.isna(value):
            return "?"

        if isinstance(value, bytes):
            value = value.decode("utf-8")

        return str(value)

    with open(output_path, "w", encoding="utf-8") as f:

        f.write(header.rstrip())
        f.write("\n\n@data\n")

        for idx in indices:
            row = df.iloc[idx]

            values = [format_value(v) for v in row]

            f.write(",".join(values) + "\n")

# --------------------------------------------------
# 5. اجرای کامل فرایند
# --------------------------------------------------

def preprocess_elliptic(file_path):

    print("Reading ARFF file...")

    data, metadata = arff.loadarff(file_path)

    df = pd.DataFrame(data)

    # تبدیل مقادیر byte به string
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(
            lambda x: x.decode("utf-8")
            if isinstance(x, bytes) else x
        )

    # ستون اول: ID
    id_column = df.columns[0]

    # ستون آخر: Class
    target_column = df.columns[-1]

    print("ID column:", id_column)
    print("Class column:", target_column)
    print("Number of samples:", len(df))

    # --------------------------------------------------
    # تقسیم داده ها: 70 درصد Train و 30 درصد Test
    # --------------------------------------------------

    indices = np.arange(len(df))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=42,
        stratify=df[target_column]
    )

    train_df = df.iloc[train_indices].copy().reset_index(drop=True)
    test_df = df.iloc[test_indices].copy().reset_index(drop=True)

    print("\nTrain samples:", len(train_df))
    print("Test samples:", len(test_df))

    # --------------------------------------------------
    # شناسایی ویژگی های عددی
    # --------------------------------------------------

    attribute_types = metadata.types()

    numeric_types = {"numeric", "real", "integer"}

    numeric_columns = [
        df.columns[i]
        for i, attr_type in enumerate(attribute_types)
        if attr_type.lower() in numeric_types
        and i != 0
        and i != len(df.columns) - 1
    ]

    print("\nNumber of numeric features:", len(numeric_columns))

    # --------------------------------------------------
    # یادگیری Threshold از Train و اعمال روی هر دو مجموعه
    # --------------------------------------------------

    thresholds = {}

    for i, col in enumerate(numeric_columns, start=1):

        threshold = find_best_threshold(
            train_df[col].values,
            train_df[target_column].values
        )

        if threshold is None:
            # ویژگی ثابت: تمام مقادیر را صفر می کنیم
            train_df[col] = apply_threshold(
                train_df[col].values, np.inf
            )
            test_df[col] = apply_threshold(
                test_df[col].values, np.inf
            )
            continue

        thresholds[col] = threshold

        train_df[col] = apply_threshold(
            train_df[col].values,
            threshold
        )

        test_df[col] = apply_threshold(
            test_df[col].values,
            threshold
        )

        if i % 10 == 0:
            print(f"Processed {i}/{len(numeric_columns)} features")

    # --------------------------------------------------
    # ذخیره فایل های ARFF
    # --------------------------------------------------

    output_dir = os.path.dirname(file_path)

    train_path = os.path.join(
        output_dir,
        "elliptic_txs_labeled_train.arff"
    )

    test_path = os.path.join(
        output_dir,
        "elliptic_txs_labeled_test.arff"
    )

    # اندیس ها پس از reset_index از صفر شروع شده اند
    save_arff_subset(
        file_path,
        train_df,
        np.arange(len(train_df)),
        train_path,
        numeric_columns
    )

    save_arff_subset(
        file_path,
        test_df,
        np.arange(len(test_df)),
        test_path,
        numeric_columns
    )

    # ذخیره Thresholdها برای بررسی
    thresholds_path = os.path.join(
        output_dir,
        "elliptic_thresholds.csv"
    )

    pd.DataFrame(
        list(thresholds.items()),
        columns=["Feature", "Threshold"]
    ).to_csv(thresholds_path, index=False)

    print("\nPreprocessing completed successfully!")
    print("Train file:", train_path)
    print("Test file:", test_path)
    print("Thresholds file:", thresholds_path)

    return train_df, test_df, thresholds


# --------------------------------------------------
# 6. اجرای برنامه
# --------------------------------------------------

file_path = r"elliptic_txs_labeled.arff"

train_df, test_df, thresholds = preprocess_elliptic(file_path)
