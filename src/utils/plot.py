import matplotlib.pyplot as plt
import seaborn as sns


def plot_saleprice_correlation(
    train_df,
    target_col="SalePrice",
    figsize=(10, 6),
    title="Correlation with SalePrice",
):
    sale_price_corr = train_df.corr(numeric_only=True)[target_col].sort_values(ascending=False)

    plt.figure(figsize=figsize)
    sns.barplot(x=sale_price_corr.values, y=sale_price_corr.index)
    plt.title(title)
    plt.xlabel("Correlation Coefficient")
    plt.ylabel("Features")
    plt.show()


def plot_correlation_heatmap(
    train_df,
    figsize=(14, 12),
    title="Correlation Matrix (Numeric Features)",
):
    corr = train_df.corr(numeric_only=True)

    plt.figure(figsize=figsize)
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title(title)
    plt.show()


def plot_ground_truth_vs_prediction(
    y_true,
    y_pred,
    figsize=(12, 6),
    title="Ground Truth vs Predicted",
):
    x = range(len(y_true))

    plt.figure(figsize=figsize)
    plt.plot(x, y_true, color="blue", linewidth=2, label="Ground Truth")
    plt.scatter(x, y_pred, color="red", s=18, alpha=0.9, label="Predicted")
    plt.title(title)
    plt.xlabel("Sample Index")
    plt.ylabel("SalePrice")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_training_history(history, figsize=(10, 5), title="Training History"):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=figsize)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()

    val_rmse_original = history.get("val_rmse_original")
    if val_rmse_original and any(v is not None for v in val_rmse_original):
        rmse_values = [v for v in val_rmse_original if v is not None]
        rmse_epochs = range(1, len(rmse_values) + 1)

        plt.figure(figsize=figsize)
        plt.plot(rmse_epochs, rmse_values, label="Val RMSE (orig)")
        plt.title("Validation RMSE (Original Scale)")
        plt.xlabel("Epoch")
        plt.ylabel("RMSE")
        plt.legend()
        plt.tight_layout()
        plt.show()
