"""Step 1: validate images, remove duplicates, preprocess and split the dataset."""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from config import ARCHITECTURES, CLASS_NAMES, DEFAULT_IMG_SIZE, Config
from src.data import file_hash, load_labels, merge_duplicate_groups, split_data
from src.preprocessing import preprocess_image
from src.utils import save_json


def main():
    cfg = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", default=cfg.images_dir)
    parser.add_argument("--labels-csv", default=cfg.labels_csv)
    parser.add_argument("--arch", choices=ARCHITECTURES, default=cfg.arch)
    parser.add_argument("--img-size", type=int)
    parser.add_argument("--no-ben-graham", action="store_true")
    args = parser.parse_args()
    size = args.img_size or DEFAULT_IMG_SIZE[args.arch]
    ben_graham = not args.no_ben_graham

    df = load_labels(args.labels_csv, args.images_dir)
    processed = Path(cfg.processed_dir)
    processed.mkdir(parents=True, exist_ok=True)

    good, problems = [], []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        try:
            if pd.isna(row.path):
                raise ValueError("Image file is missing")
            image = preprocess_image(row.path, size, ben_graham)
            target = processed / f"{row.image_id}.png"
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("PNG encoding failed")
            encoded.tofile(str(target))
            good.append({"image_id": row.image_id, "label": row.label,
                         "group": row.group, "hash": file_hash(row.path),
                         "processed_path": str(target.resolve())})
        except (ValueError, cv2.error) as error:
            problems.append({"image_id": row.image_id, "problem": str(error)})
        if i % 500 == 0:
            print(f"Processed {i}/{len(df)}")

    if not good:
        raise RuntimeError("No readable images. Check --images-dir and --labels-csv.")

    clean = merge_duplicate_groups(pd.DataFrame(good))
    train, val, test = split_data(clean, cfg.val_fraction, cfg.test_fraction, cfg.seed)

    split_dir = Path(cfg.outputs_dir) / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(split_dir / f"{name}.csv", index=False)
    pd.DataFrame(problems, columns=["image_id", "problem"]).to_csv(
        split_dir / "bad_images.csv", index=False)

    save_json({"img_size": size, "ben_graham": ben_graham},
              split_dir / "preprocessing.json")

    table = pd.DataFrame(
        {name: part["label"].value_counts().reindex(range(5), fill_value=0)
         for name, part in (("train", train), ("val", val), ("test", test))})
    table.index = CLASS_NAMES
    table.to_csv(split_dir / "class_distribution.csv")
    print(table)
    print(f"Missing/corrupted: {len(problems)} | "
          f"Duplicates removed: {len(good) - len(clean)}")


if __name__ == "__main__":
    main()
