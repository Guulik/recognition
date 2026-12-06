import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from ai_edge_litert.interpreter import Interpreter


def classify(image_path, model_path, labels, threads):
    interpreter = Interpreter(model_path=str(model_path), num_threads=threads)
    interpreter.allocate_tensors()
    src, dst = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    if tuple(src["shape"]) != (1, 224, 224, 3) or src["dtype"] != np.float32:
        raise ValueError("Expected a float32 MobileNetV2 input [1, 224, 224, 3]")
    with Image.open(image_path) as image:
        image = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (224, 224))
        batch = np.asarray(image, dtype=np.float32)[None, ...] / 127.5 - 1.0
    interpreter.set_tensor(src["index"], batch)
    interpreter.invoke()
    scores = interpreter.get_tensor(dst["index"])[0]
    if len(labels) != len(scores):
        raise ValueError("Labels must match the number of model outputs")
    order = np.argsort(scores)[::-1][:5]
    return [(labels[i], float(scores[i])) for i in order]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("baseline.tflite"))
    parser.add_argument("--labels", type=Path, default=Path("labels.txt"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    labels = args.labels.read_text(encoding="utf-8").splitlines()
    for name, score in classify(args.image, args.model, labels, args.threads):
        print(f"{name}: {score:.2%}")
