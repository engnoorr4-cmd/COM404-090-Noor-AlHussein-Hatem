"""Step 3: final evaluation. Run on the test split once, after all tuning."""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import Config
from src.data import make_dataset
from src.metrics import evaluate_predictions
from src.model import ResNetPreprocess  # noqa: F401  (registers the custom layer)
from src.plots import plot_confusion_matrix, plot_roc
from src.utils import load_json, save_json
from train import read_split


def main():
    cfg = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--model", default=str(Path(cfg.models_dir) / "best_model.keras"))
    args = parser.parse_args()

    if not Path(args.model).is_file():
        raise FileNotFoundError(f"Model not found: {args.model}. Run train.py first.")
    run = load_json(Path(args.model).parent / "run_config.json")
    df = read_split(cfg, args.split)
    model = tf.keras.models.load_model(args.model)
    ds = make_dataset(df, run["img_size"], run["batch_size"])

    probabilities = model.predict(ds)
    results, report, cm = evaluate_predictions(df["label"], probabilities)

    out = Path(cfg.outputs_dir) / f"evaluation_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    save_json(results, out / "metrics.json")
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    plot_confusion_matrix(cm, out / "confusion_matrix.png")
    plot_roc(df["label"], probabilities, out / "roc_curves.png")

    table = df[["image_id", "label"]].copy()
    table["predicted"] = probabilities.argmax(axis=1)
    table["confidence"] = probabilities.max(axis=1)
    table.to_csv(out / "predictions.csv", index=False)

    print(report)
    for key, value in results.items():
        print(f"{key}: {value}")
    print("Saved to", out)


if __name__ == "__main__":
    main()
