"""Original notebook loading, MI and preprocessing functions; extracted verbatim from cells 5, 10 and 11, with required imports."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Cell 5: Dataset-loading functions


def find_class_file(folder, class_name):
    folder = Path(folder)

    matches = []

    for p in folder.iterdir():
        if not p.is_file():
            continue

        if p.stem.lower() == class_name.lower():
            matches.append(p)

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No file found for class '{class_name}' inside {folder}"
        )

    if len(matches) > 1:
        print(f"Warning: multiple files found for {class_name}:")
        for m in matches:
            print(m)

    return matches[0]


def reduce_memory(df):
    for col in df.columns:

        if pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")

        elif pd.api.types.is_integer_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="integer")

    return df


def load_file(path, class_name):
    path = Path(path)

    print(f"Loading {class_name}: {path.name}")

    ext = path.suffix.lower()

    if ext == ".csv":
        df = pd.read_csv(path, low_memory=False)

    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path)

    elif ext == ".parquet":
        df = pd.read_parquet(path)

    else:
        raise ValueError(f"Unsupported format: {path}")

    # Remove accidental index columns
    unnamed = [
        c for c in df.columns
        if str(c).lower().startswith("unnamed")
    ]

    if unnamed:
        df = df.drop(columns=unnamed)

    # Remove pre-existing target columns to prevent target leakage
    target_names = {
        "label",
        "class",
        "attack",
        "attack_type",
        "attack type",
        "attack_category",
        "attack category"
    }

    leakage_cols = [
        c for c in df.columns
        if str(c).strip().lower() in target_names
    ]

    if leakage_cols:
        print("  Removing existing target columns:", leakage_cols)
        df = df.drop(columns=leakage_cols)

    df = reduce_memory(df)

    df["label"] = class_name

    print(f"  Rows: {len(df):,}")
    print(f"  Features: {df.shape[1] - 1}")

    return df


def load_folder(folder, class_names):
    frames = []
    reference_features = None

    for cls in class_names:

        path = find_class_file(folder, cls)
        df = load_file(path, cls)

        current_features = list(df.drop(columns="label").columns)

        if reference_features is None:
            reference_features = current_features

        else:
            if set(current_features) != set(reference_features):
                missing = set(reference_features) - set(current_features)
                extra = set(current_features) - set(reference_features)

                raise ValueError(
                    f"Feature mismatch in class {cls}\n"
                    f"Missing: {missing}\n"
                    f"Extra: {extra}"
                )

            df = df[reference_features + ["label"]]

        frames.append(df)

    output = pd.concat(
        frames,
        axis=0,
        ignore_index=True,
        copy=False
    )

    return output

# Cell 10: Feature-selection functions

def stratified_sample(X, y, max_samples=200_000, seed=42):

    if len(X) <= max_samples:
        return X.copy(), y.copy()

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=max_samples,
        random_state=seed
    )

    indices, _ = next(splitter.split(X, y))

    return (
        X.iloc[indices].copy(),
        y.iloc[indices].copy()
    )


def prepare_for_mi(X):
    """
    Temporary one-to-one encoding only for MI ranking.
    Does not alter the original dataset.
    """

    encoded = pd.DataFrame(index=X.index)

    for col in X.columns:

        series = X[col]

        if pd.api.types.is_numeric_dtype(series):

            s = pd.to_numeric(series, errors="coerce")

            median = s.median()

            if pd.isna(median):
                median = 0

            encoded[col] = (
                s.replace([np.inf, -np.inf], np.nan)
                 .fillna(median)
                 .astype(np.float32)
            )

        else:

            s = series.astype(str).fillna("__MISSING__")

            codes, _ = pd.factorize(s)

            encoded[col] = codes.astype(np.int32)

    return encoded


def select_top_features(
    X,
    y,
    k=15,
    sample_size=200_000,
    seed=42
):

    X_sample, y_sample = stratified_sample(
        X,
        y,
        max_samples=sample_size,
        seed=seed
    )

    print(
        f"Calculating Mutual Information using "
        f"{len(X_sample):,} training samples..."
    )

    X_mi = prepare_for_mi(X_sample)

    mi = mutual_info_classif(
        X_mi,
        y_sample,
        random_state=seed
    )

    scores = pd.DataFrame({
        "Feature": X_mi.columns,
        "MI": mi
    })

    scores = scores.sort_values(
        "MI",
        ascending=False
    ).reset_index(drop=True)

    selected = scores.head(k)["Feature"].tolist()

    return selected, scores

# Cell 11: Final preprocessing functions

def build_preprocessor(X):

    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = [
        c for c in X.columns
        if c not in numeric_cols
    ]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )
        )
    ])

    transformers = []

    if numeric_cols:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_cols
            )
        )

    if categorical_cols:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_cols
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def fit_transform_data(
    X_train,
    X_test,
    selected_features
):

    preprocessor = build_preprocessor(
        X_train[selected_features]
    )

    X_train_processed = preprocessor.fit_transform(
        X_train[selected_features]
    )

    X_test_processed = preprocessor.transform(
        X_test[selected_features]
    )

    X_train_processed = np.asarray(
        X_train_processed,
        dtype=np.float32
    )

    X_test_processed = np.asarray(
        X_test_processed,
        dtype=np.float32
    )

    return (
        X_train_processed,
        X_test_processed,
        preprocessor
    )
