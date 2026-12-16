"""Step 4: classify a new fundus image."""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import CLASS_NAMES, CLASS_NAMES_AR, DISCLAIMER, Config
from src.model import ResNetPreprocess  # noqa: F401  (registers the custom layer)
from src.plots import plot_probabilities
from src.preprocessing import preprocess_image
from src.utils import load_json


def predict_image(model, image_path, img_size: int, ben_graham: bool) -> dict:
    image = preprocess_image(image_path, img_size, ben_graham)
    batch = image[np.newaxis].astype("float32")
    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return {"class_id": index, "class_name": CLASS_NAMES[index],
            "class_name_ar": CLASS_NAMES_AR[index],
            "confidence": float(probabilities[index]),
            "probabilities": probabilities}


def main():
    cfg = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="path to a retinal fundus image")
    parser.add_argument("--model", default=str(Path(cfg.models_dir) / "best_model.keras"))
    args = parser.parse_args()

    try:
        if not Path(args.model).is_file():
            raise ValueError(f"Model not found: {args.model}. Run train.py first.")
        run = load_json(Path(args.model).parent / "run_config.json")
        model = tf.keras.models.load_model(args.model)
        result = predict_image(model, args.image, run["img_size"], run["ben_graham"])
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"Error: {error}")

    print(f"\nPredicted class : {result['class_id']}")
    print(f"Grade           : {result['class_name']} ({result['class_name_ar']})")
    print(f"Confidence      : {result['confidence']:.2%}")
    print("Probabilities:")
    for name, p in zip(CLASS_NAMES, result["probabilities"]):
        print(f"  {name:<18}{p:7.2%}")

    out = Path(cfg.outputs_dir) / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    chart = out / f"{Path(args.image).stem}_probabilities.png"
    plot_probabilities(result["probabilities"], chart)
    print("Chart:", chart)
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
