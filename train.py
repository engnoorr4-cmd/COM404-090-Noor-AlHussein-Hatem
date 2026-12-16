"""Step 2: two-phase training. Uses ONLY the training and validation splits."""
import argparse
from pathlib import Path

import pandas as pd
import tensorflow as tf

from config import ARCHITECTURES, Config
from src.data import compute_class_weights, make_dataset
from src.metrics import ValidationScores
from src.model import build_model, compile_model, unfreeze_top_layers
from src.plots import plot_history
from src.utils import load_json, save_json, set_seed


def read_split(cfg, name):
    path = Path(cfg.outputs_dir) / "splits" / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run prepare_data.py first.")
    return pd.read_csv(path, dtype={"image_id": str})


def diagnose_fit(history):
    """Simple heuristic reading of the best epoch (inspect the curves too)."""
    best = history.loc[history["val_qwk"].idxmax()]
    gap = best["accuracy"] - best["val_accuracy"]
    if gap > 0.10 or best["val_loss"] > 1.5 * best["loss"]:
        return "Possible OVERFITTING: training is much better than validation."
    if best["accuracy"] < 0.60 and best["val_accuracy"] < 0.60:
        return "Possible UNDERFITTING: both training and validation are weak."
    return "No strong sign of over/underfitting from this heuristic."


def main():
    cfg = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHITECTURES, default=cfg.arch)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--head-epochs", type=int, default=cfg.head_epochs)
    parser.add_argument("--finetune-epochs", type=int, default=cfg.finetune_epochs)
    parser.add_argument("--class-weight-mode", default=cfg.class_weight_mode,
                        choices=["balanced", "sqrt", "none"])
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random initialisation (for offline smoke tests only)")
    args = parser.parse_args()

    prep = load_json(Path(cfg.outputs_dir) / "splits" / "preprocessing.json")
    cfg.arch, cfg.batch_size = args.arch, args.batch_size
    cfg.head_epochs, cfg.finetune_epochs = args.head_epochs, args.finetune_epochs
    cfg.class_weight_mode = args.class_weight_mode
    cfg.pretrained = not args.no_pretrained and cfg.arch != "cnn"
    cfg.img_size, cfg.ben_graham = prep["img_size"], prep["ben_graham"]
    set_seed(cfg.seed)

    train_df, val_df = read_split(cfg, "train"), read_split(cfg, "val")
    train_ds = make_dataset(train_df, cfg.img_size, cfg.batch_size,
                            training=True, seed=cfg.seed)
    val_ds = make_dataset(val_df, cfg.img_size, cfg.batch_size)
    class_weights = compute_class_weights(train_df["label"].to_numpy(),
                                          cfg.class_weight_mode)
    print("Class weights:", class_weights)

    model, backbone = build_model(cfg.arch, cfg.img_size, cfg.dense_units,
                                  cfg.dropout, cfg.pretrained)

    models_dir, outputs_dir = Path(cfg.models_dir), Path(cfg.outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    log_path = outputs_dir / "training_log.csv"
    save_json(cfg.to_dict(), models_dir / "run_config.json")

    # One checkpoint object for both phases: it remembers the best score overall.
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(models_dir / "best_model.keras"), monitor="val_qwk", mode="max",
        save_best_only=True, verbose=1)

    histories = []

    def run_phase(phase, epochs, learning_rate):
        if epochs <= 0:
            return
        compile_model(model, learning_rate)   # recompile after (un)freezing
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=epochs,
            class_weight=class_weights,
            callbacks=[
                ValidationScores(val_ds, val_df["label"]),   # must be first
                checkpoint,
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_qwk", mode="max", patience=cfg.patience,
                    restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7),
            ])
        frame = pd.DataFrame(history.history)
        frame.insert(0, "phase", phase)
        histories.append(frame)
        pd.concat(histories, ignore_index=True).to_csv(log_path, index=False)

    print("\n=== Phase 1: train the classification head ===")
    run_phase(1, cfg.head_epochs, cfg.head_lr)

    if backbone is not None:
        print("\n=== Phase 2: fine-tuning ===")
        unfreeze_top_layers(backbone, cfg.unfreeze_layers)
        run_phase(2, cfg.finetune_epochs, cfg.finetune_lr)
    else:
        run_phase(2, cfg.finetune_epochs, cfg.head_lr / 3)

    if not histories:
        raise ValueError("Set at least one of --head-epochs / --finetune-epochs above 0.")
    history = pd.concat(histories, ignore_index=True)
    plot_history(history, outputs_dir / "training_curves.png")
    print(diagnose_fit(history))
    print("Best model saved to", models_dir / "best_model.keras")


if __name__ == "__main__":
    main()
