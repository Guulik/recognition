import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.applications import mobilenet_v2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    model = mobilenet_v2.MobileNetV2(weights="imagenet", input_shape=(224, 224, 3))
    with Image.open(args.image) as image:
        image = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (224, 224))
        batch = np.asarray(image, dtype=np.float32)[None, ...]
    probabilities = model(mobilenet_v2.preprocess_input(batch), training=False).numpy()
    for _, label, score in mobilenet_v2.decode_predictions(probabilities, top=5)[0]:
        print(f"{label}: {score:.2%}")


if __name__ == "__main__":
    main()
