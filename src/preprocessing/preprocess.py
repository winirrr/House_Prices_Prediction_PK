import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

from .feature_selection import feature_selection


class HousePricesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X.values, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.float32)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def split_data(X, y, val_size=0.2, random_state=42, shuffle=True):
    if len(X) != len(y):
        raise ValueError("X and y must have the same length.")
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1.")

    indices = X.index
    if shuffle:
        indices = X.sample(frac=1.0, random_state=random_state).index

    split_idx = int((1 - val_size) * len(indices))
    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]

    X_train = X.loc[train_idx]
    X_val = X.loc[val_idx]
    y_train = y.loc[train_idx]
    y_val = y.loc[val_idx]

    return X_train, X_val, y_train, y_val

def create_dataloaders(
    X_train,
    y_train,
    X_val,
    y_val,
    batch_size=64,
    num_workers=0,
    pin_memory=False,
):
    train_dataset = HousePricesDataset(X_train, y_train)
    val_dataset = HousePricesDataset(X_val, y_val)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_dataloader, val_dataloader


def preprocess_data(
    df,
    target_col="SalePrice",
    val_size=0.2,
    random_state=42,
    batch_size=64,
    num_workers=0,
    pin_memory=False,
    use_feature_selection=False,
    feature_selection_threshold=0.5,
    apply_log1p_target=True,
):
    if use_feature_selection:
        df = feature_selection(
            df=df,
            target_col=target_col,
            threshold=feature_selection_threshold,
        )

    numeric_df = df.select_dtypes(include="number").copy()
    numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))

    if target_col not in numeric_df.columns:
        raise ValueError(f"target_col '{target_col}' not found in numeric columns.")

    X = numeric_df.drop(columns=[target_col])
    y = numeric_df[target_col]

    if apply_log1p_target:
        if (y <= -1).any():
            raise ValueError(
                f"Cannot apply log1p to target '{target_col}' because values <= -1 exist."
            )
        y = np.log1p(y)

    X_train, X_val, y_train, y_val = split_data(
        X,
        y,
        val_size=val_size,
        random_state=random_state,
        shuffle=True,
    )

    train_dataloader, val_dataloader = create_dataloaders(
        X_train,
        y_train,
        X_val,
        y_val,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_train": y_train,
        "y_val": y_val,
        "train_dataloader": train_dataloader,
        "val_dataloader": val_dataloader,
        "target_transform": "log1p" if apply_log1p_target else None,
    }
