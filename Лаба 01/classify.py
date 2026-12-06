import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.applications import efficientnet, mobilenet_v2, resnet50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    models = [
        ("ResNet50", resnet50.ResNet50, resnet50),
        ("MobileNetV2", mobilenet_v2.MobileNetV2, mobilenet_v2),
        ("EfficientNetB0", efficientnet.EfficientNetB0, efficientnet),
    ]
    samples = []
    for path in args.images:
        with Image.open(path) as image:
            fitted = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (224, 224))
            samples.append(np.asarray(fitted, dtype=np.float32))
    batch = np.stack(samples)

    with args.output.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image", "model", "rank", "imagenet_id", "label", "score"])
        for name, constructor, module in models:
            model = constructor(weights="imagenet")
            scores = model.predict(module.preprocess_input(batch.copy()), verbose=0)
            for path, labels in zip(args.images, module.decode_predictions(scores, top=5)):
                for rank, (class_id, label, score) in enumerate(labels, 1):
                    writer.writerow([path, name, rank, class_id, label, f"{score:.6f}"])


if __name__ == "__main__":
    main()
