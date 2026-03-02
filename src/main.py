import argparse
from pathlib import Path

def load_yaml_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load config files. Install it with: pip install pyyaml"
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_scheduler(optimizer, scheduler_cfg):
    import torch

    if not scheduler_cfg or not scheduler_cfg.get("enabled", False):
        return None

    name = scheduler_cfg.get("name")
    if name == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=scheduler_cfg.get("mode", "min"),
            factor=scheduler_cfg.get("factor", 0.1),
            patience=scheduler_cfg.get("patience", 5),
        )

    raise ValueError(f"Unsupported scheduler name: {name}")


def save_history_plot(history, output_path: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for --save-plot. Install it with: pip install matplotlib"
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.title("Training History")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Train House Prices MLP model")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("src/data/train.csv"),
        help="Path to training CSV",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("src/config/model.yaml"),
        help="Path to model config YAML",
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        default=Path("src/config/train.yaml"),
        help="Path to train config YAML",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for dataloaders",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Validation split ratio",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for data splitting",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="SalePrice",
        help="Target column name",
    )
    parser.add_argument(
        "--no-log1p-target",
        action="store_true",
        help="Disable log1p transform on target",
    )
    parser.add_argument(
        "--use-feature-selection",
        action="store_true",
        help="Enable feature selection before training",
    )
    parser.add_argument(
        "--feature-threshold",
        type=float,
        default=0.5,
        help="Feature selection correlation threshold",
    )
    parser.add_argument(
        "--save-plot",
        action="store_true",
        help="Save training history plot",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("src/checkpoints/training_history.png"),
        help="Output path for training history plot",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    import pandas as pd
    import torch

    from engine.train import train_model
    from models.mlp import MLP
    from preprocessing.preprocess import preprocess_data

    model_cfg = load_yaml_config(args.model_config).get("model", {})
    train_cfg = load_yaml_config(args.train_config)

    df = pd.read_csv(args.data_path)
    result = preprocess_data(
        df=df,
        target_col=args.target_col,
        val_size=args.val_size,
        random_state=args.random_state,
        batch_size=args.batch_size,
        use_feature_selection=args.use_feature_selection,
        feature_selection_threshold=args.feature_threshold,
        apply_log1p_target=not args.no_log1p_target,
    )

    input_size = result["X_train"].shape[1]
    model = MLP(
        input_size=input_size,
        hidden_sizes=model_cfg.get("hidden_sizes", [128, 64, 32]),
        output_size=model_cfg.get("output_size", 1),
    )

    optimizer_cfg = train_cfg.get("optimizer", {})
    optimizer_name = optimizer_cfg.get("name", "Adam")
    if optimizer_name != "Adam":
        raise ValueError(f"Unsupported optimizer name: {optimizer_name}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=optimizer_cfg.get("lr", 1e-3),
        weight_decay=optimizer_cfg.get("weight_decay", 0.0),
    )

    criterion = torch.nn.MSELoss()
    scheduler = build_scheduler(optimizer, train_cfg.get("scheduler"))

    train_section = train_cfg.get("train", {})
    checkpoint_dir_cfg = Path(train_section.get("checkpoint_dir", "checkpoints"))
    if not checkpoint_dir_cfg.is_absolute():
        if checkpoint_dir_cfg.parts and checkpoint_dir_cfg.parts[0] == "src":
            checkpoint_dir = checkpoint_dir_cfg
        else:
            checkpoint_dir = Path("src") / checkpoint_dir_cfg
    else:
        checkpoint_dir = checkpoint_dir_cfg

    history = train_model(
        model=model,
        train_dataloader=result["train_dataloader"],
        val_dataloader=result["val_dataloader"],
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=train_section.get("num_epochs", 100),
        scheduler=scheduler,
        early_stopping_patience=train_section.get("early_stopping_patience", 10),
        early_stopping_min_delta=train_section.get("early_stopping_min_delta", 0.0),
        checkpoint_dir=str(checkpoint_dir),
        checkpoint_interval=train_section.get("checkpoint_interval", 10),
        target_transform=result["target_transform"],
    )

    if args.save_plot:
        save_history_plot(history, args.plot_path)
        print(f"Saved training history plot to: {args.plot_path}")


if __name__ == "__main__":
    main()
