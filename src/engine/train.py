import os

import torch

def train_model(
    model,
    train_dataloader,
    val_dataloader,
    criterion,
    optimizer,
    num_epochs=100,
    scheduler=None,
    early_stopping_patience=10,
    early_stopping_min_delta=0.0,
    checkpoint_dir="checkpoints",
    checkpoint_interval=10,
    target_transform=None,
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_rmse_original": [],
    }

    for epoch in range(num_epochs):
        model.train()
        train_total_loss = 0.0
        for X_batch, y_batch in train_dataloader:
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_total_loss += loss.item() * X_batch.size(0)

        train_loss = train_total_loss / len(train_dataloader.dataset)

        model.eval()
        val_total_loss = 0.0
        val_total_squared_error_original = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_dataloader:
                outputs = model(X_batch)
                loss = criterion(outputs.squeeze(), y_batch)
                val_total_loss += loss.item() * X_batch.size(0)

                if target_transform == "log1p":
                    pred_original = torch.expm1(outputs.squeeze())
                    target_original = torch.expm1(y_batch)
                    squared_error_original = (pred_original - target_original) ** 2
                    val_total_squared_error_original += squared_error_original.sum().item()

        val_loss = val_total_loss / len(val_dataloader.dataset)
        val_rmse_original = None
        if target_transform == "log1p":
            val_mse_original = val_total_squared_error_original / len(val_dataloader.dataset)
            val_rmse_original = val_mse_original ** 0.5

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse_original"].append(val_rmse_original)

        if scheduler is not None:
            if scheduler.__class__.__name__ == "ReduceLROnPlateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        log_line = (
            f"Epoch [{epoch+1}/{num_epochs}] - "
            f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
        )
        if val_rmse_original is not None:
            log_line += f", Val RMSE (orig): {val_rmse_original:.4f}"
        print(log_line)

        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_path = f"{checkpoint_dir}/epoch_{epoch+1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "target_transform": target_transform,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint: {checkpoint_path}")

        if val_loss < (best_val_loss - early_stopping_min_delta):
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= early_stopping_patience:
            print(
                f"Early stopping triggered at epoch {epoch+1}. "
                f"Best val loss: {best_val_loss:.4f}"
            )
            break

    return history
