import torch


def evaluate_model(model, dataloader, criterion=None, target_transform=None):
    model.eval()

    total_loss = 0.0
    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_samples = 0

    y_true_batches = []
    y_pred_batches = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            outputs = model(X_batch).reshape(-1)
            targets = y_batch.reshape(-1)

            if criterion is not None:
                loss = criterion(outputs, targets)
                total_loss += loss.item() * X_batch.size(0)

            if target_transform == "log1p":
                pred_original = torch.expm1(outputs)
                target_original = torch.expm1(targets)
            else:
                pred_original = outputs
                target_original = targets

            squared_error = (pred_original - target_original) ** 2
            absolute_error = torch.abs(pred_original - target_original)

            total_squared_error += squared_error.sum().item()
            total_absolute_error += absolute_error.sum().item()
            total_samples += X_batch.size(0)

            y_true_batches.append(target_original.cpu())
            y_pred_batches.append(pred_original.cpu())

    if total_samples == 0:
        raise ValueError("Dataloader is empty. Cannot evaluate model.")

    y_true = torch.cat(y_true_batches).numpy()
    y_pred = torch.cat(y_pred_batches).numpy()

    result = {
        "y_true": y_true,
        "y_pred": y_pred,
        "rmse": (total_squared_error / total_samples) ** 0.5,
        "mae": total_absolute_error / total_samples,
    }

    if criterion is not None:
        result["loss"] = total_loss / total_samples

    return result
