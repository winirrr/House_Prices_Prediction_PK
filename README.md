# House Prices Prediction (MLP)

This project trains a simple PyTorch MLP model on the Kaggle House Prices dataset.

Scope:
- Dataset: `House Prices - Advanced Regression Techniques` (Kaggle)
- Features: numeric columns only
- Target: `SalePrice`
- Model: simple feed-forward MLP

## Project Structure

- `src/main.py`: CLI entrypoint for training
- `src/preprocessing/`: preprocessing and optional feature selection
- `src/models/mlp.py`: MLP model
- `src/engine/train.py`: training loop
- `src/engine/test.py`: evaluation/inference helpers
- `src/utils/plot.py`: plotting utilities
- `src/config/`: YAML configs for model/training

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Data

Place Kaggle training CSV at:

- `src/data/train.csv` (default used by CLI)

You can change it with `--data-path`.

## Train with CLI

Default run:

```bash
python src/main.py
```

Train and save training curve:

```bash
python src/main.py --save-plot
```

Use feature selection:

```bash
python src/main.py --use-feature-selection --feature-threshold 0.4
```

Disable `log1p` on target:

```bash
python src/main.py --no-log1p-target
```

See all options:

```bash
python src/main.py --help
```

## Notes

- By default, the pipeline applies `log1p` to `SalePrice` for more stable training.
- Validation logs include loss in training space and RMSE in original price scale when `log1p` is enabled.
- Checkpoints are saved to `src/checkpoints/` by default.
