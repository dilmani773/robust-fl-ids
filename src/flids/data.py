"""Load, clean, split and partition the intrusion detection data.

Order of steps matters for honest evaluation:
1. Drop leaky columns and duplicate rows.
2. Split into train, validation and test (stratified).
3. Fit the preprocessor on train only.
4. Split the training data across clients.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ---------- 1. Load and clean ----------

def load_and_clean(cfg: dict) -> pd.DataFrame:
    """Read the raw CSV, drop leaky columns, missing labels and duplicates."""
    dcfg = cfg["data"]
    df = pd.read_csv(dcfg["raw_csv"], low_memory=False)
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns.")

    label_col = dcfg["label_col"]
    if label_col not in df.columns:
        raise KeyError(
            f"Label column '{label_col}' not found. "
            f"Columns are: {list(df.columns)}"
        )

    drop = [c for c in dcfg["drop_cols"] if c in df.columns]
    df = df.drop(columns=drop)
    print(f"Dropped columns: {drop}")

    df = df.dropna(subset=[label_col])

    # Optional: merge classes that the features cannot tell apart.
    label_map = dcfg.get("label_map") or {}
    if label_map:
        df[label_col] = df[label_col].replace(label_map)
        print(f"Merged labels: {label_map}")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df):,} duplicate rows. {len(df):,} rows left.")

    # Rows with identical features but different labels cannot be learned.
    feature_cols = [c for c in df.columns if c != label_col]
    row_hash = pd.util.hash_pandas_object(df[feature_cols], index=False)
    n_labels = df.groupby(row_hash)[label_col].transform("nunique")
    conflict = (n_labels > 1).to_numpy()
    print(f"Rows with the same features but different labels: {conflict.sum():,}")
    if conflict.any():
        print(df.loc[conflict, label_col].value_counts().to_string())
    if dcfg.get("drop_conflicting", True) and conflict.any():
        df = df.loc[~conflict].reset_index(drop=True)
        print(f"Dropped conflicting rows. {len(df):,} rows left.")

    print("Class counts after cleaning:")
    print(df[label_col].value_counts().to_string())
    return df


# ---------- 2. Split ----------

def split_data(df: pd.DataFrame, cfg: dict, seed: int):
    """Stratified split into train, validation and test sets.

    The test set is made first and is never used for tuning.
    """
    dcfg = cfg["data"]
    y = df[dcfg["label_col"]]

    train_val, test = train_test_split(
        df, test_size=dcfg["test_size"], stratify=y, random_state=seed
    )
    # val_size is a share of the full data, so rescale it.
    val_share = dcfg["val_size"] / (1.0 - dcfg["test_size"])
    train, val = train_test_split(
        train_val,
        test_size=val_share,
        stratify=train_val[dcfg["label_col"]],
        random_state=seed,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------- 3. Preprocess ----------

def as_text(series: pd.Series) -> pd.Series:
    """Turn a column into plain strings. Missing values become "MISSING".

    In pandas 3, astype(str) keeps NaN as NaN, so we fill it first.
    """
    return series.astype(object).where(series.notna(), "MISSING").astype(str)


@dataclass
class Preprocessor:
    """Turns a DataFrame into float features and integer labels.

    Everything is learned from the training set only.
    """
    label_col: str
    categorical_cols: list
    log_transform: bool = True

    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        self.categorical_cols = [c for c in self.categorical_cols if c in train.columns]
        features = train.drop(columns=[self.label_col])

        # Numeric columns: everything that is not categorical and is a number.
        self.numeric_cols = [
            c for c in features.columns
            if c not in self.categorical_cols and pd.api.types.is_numeric_dtype(features[c])
        ]
        ignored = set(features.columns) - set(self.numeric_cols) - set(self.categorical_cols)
        if ignored:
            print(f"Warning: ignoring non numeric columns: {sorted(ignored)}")

        num = train[self.numeric_cols].astype(float)
        self.fill_values = num.median()
        num = num.fillna(self.fill_values)
        # Only log transform columns that are never negative in train.
        self.log_cols = [c for c in self.numeric_cols if (num[c] >= 0).all()] if self.log_transform else []
        num = self._log(num)
        self.mean = num.mean()
        self.std = num.std().replace(0, 1.0)

        # Categories seen in train. Unseen values at test time become all zeros.
        self.categories = {
            c: sorted(as_text(train[c]).unique().tolist()) for c in self.categorical_cols
        }

        # Class names in a fixed order.
        self.classes = sorted(as_text(train[self.label_col]).unique().tolist())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        return self

    def _log(self, num: pd.DataFrame) -> pd.DataFrame:
        num = num.copy()
        for c in self.log_cols:
            num[c] = np.log1p(num[c].clip(lower=0))
        return num

    def transform(self, df: pd.DataFrame):
        num = df[self.numeric_cols].astype(float).fillna(self.fill_values)
        num = self._log(num)
        num = ((num - self.mean) / self.std).to_numpy(dtype=np.float32)

        cat_parts = []
        for c in self.categorical_cols:
            values = as_text(df[c]).to_numpy()
            onehot = np.zeros((len(df), len(self.categories[c])), dtype=np.float32)
            for j, cat in enumerate(self.categories[c]):
                onehot[:, j] = values == cat
            cat_parts.append(onehot)

        X = np.concatenate([num] + cat_parts, axis=1) if cat_parts else num

        labels = as_text(df[self.label_col])
        unknown = set(labels) - set(self.classes)
        if unknown:
            raise ValueError(f"Labels not seen in train: {unknown}")
        y = labels.map(self.class_to_idx).to_numpy(dtype=np.int64)
        return X, y


# ---------- 4. Partition across clients ----------

def partition_iid(y: np.ndarray, num_clients: int, seed: int) -> list:
    """Shuffle and split indices into equal parts."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return [np.sort(part) for part in np.array_split(idx, num_clients)]


def partition_dirichlet(
    y: np.ndarray, num_clients: int, alpha: float, seed: int, min_samples: int = 50
) -> list:
    """Label skew split using a Dirichlet distribution.

    Small alpha (for example 0.1) means each client sees only a few classes.
    Large alpha (for example 100) is close to IID.
    We resample until every client has at least min_samples rows.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    for _ in range(1000):
        client_idx = [[] for _ in range(num_clients)]
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            props = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx_c, cuts)):
                client_idx[k].extend(part.tolist())
        if min(len(p) for p in client_idx) >= min_samples:
            return [np.sort(np.array(p, dtype=np.int64)) for p in client_idx]
    raise RuntimeError(
        "Could not give every client enough samples. "
        "Use fewer clients, a larger alpha or a smaller min_samples."
    )


def partition(y: np.ndarray, cfg: dict, seed: int) -> list:
    """Pick the partition method from the config."""
    fcfg = cfg["federated"]
    if fcfg["partition"] == "iid":
        return partition_iid(y, fcfg["num_clients"], seed)
    if fcfg["partition"] == "dirichlet":
        return partition_dirichlet(
            y, fcfg["num_clients"], fcfg["dirichlet_alpha"], seed,
            fcfg.get("min_samples_per_client", 50),
        )
    raise ValueError(f"Unknown partition: {fcfg['partition']}")


def describe_partition(parts: list, y: np.ndarray, classes: list) -> pd.DataFrame:
    """Table of class counts per client. Useful to check non-IID splits."""
    rows = []
    for k, idx in enumerate(parts):
        counts = np.bincount(y[idx], minlength=len(classes))
        rows.append({"client": k, "total": len(idx), **dict(zip(classes, counts))})
    return pd.DataFrame(rows).set_index("client")