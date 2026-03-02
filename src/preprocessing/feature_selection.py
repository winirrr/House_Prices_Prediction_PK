import pandas as pd
import numpy as np

def feature_selection(df, target_col="SalePrice", threshold=0.5):
    """
    Select features based on correlation with the target variable.

    Parameters:
    df (pd.DataFrame): The input DataFrame.
    target_col (str): The name of the target column.
    threshold (float): The minimum absolute correlation required to keep a feature. (default: 0.5)

    Returns:
    pd.DataFrame: A DataFrame containing only the selected features and the target column.
    """
    # Calculate correlation with the target variable
    corr = df.corr(numeric_only=True)[target_col].abs()

    # Select features that meet the threshold
    selected_features = corr[corr >= threshold].index.tolist()

    # Ensure the target column is included
    if target_col not in selected_features:
        selected_features.append(target_col)

    return df[selected_features]  