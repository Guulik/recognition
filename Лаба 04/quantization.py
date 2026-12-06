import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds


def examples(split, size, data_dir):
    dataset = tfds.load("cats_vs_dogs", as_supervised=True, split=split, data_dir=data_dir)
    for image, label in dataset:
        batch = tf.image.resize(image, size, antialias=True)[None, ...].numpy()
        yield batch, int(label.numpy())


def convert(model_path, representative):
    def calibration_data():
        for image, _ in representative:
            yield [image]

    converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
    float_model = converter.convert()
    converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = calibration_data
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return float_model, converter.convert()


def evaluate(content, test, threads):
    engine = tf.lite.Interpreter(model_content=content, num_threads=threads)
    engine.allocate_tensors()
    input_spec, output_spec = engine.get_input_details()[0], engine.get_output_details()[0]
    quantized = input_spec["dtype"] == np.int8

    def infer(image):
        if quantized:
            scale, zero = input_spec["quantization"]
            image = np.clip(np.rint(image / scale + zero), -128, 127).astype(np.int8)
        engine.set_tensor(input_spec["index"], image)
        engine.invoke()
        # Positive output scale leaves the ordering of scores unchanged.
        return int(np.argmax(engine.get_tensor(output_spec["index"])[0]))

    for image, _ in test[:10]:
        infer(image)
    timings, correct = [], 0
    for image, label in test:
        start = perf_counter()
        predicted = infer(image)
        timings.append((perf_counter() - start) * 1000)
        correct += predicted == label
    return {"bytes": len(content), "median_ms": median(timings),
            "top1_accuracy": correct / len(test), "images": len(test)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="SavedModel export of the cats_vs_dogs classifier")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    if min(args.size, args.threads) < 1:
        parser.error("size and threads must be positive")
    size = (args.size, args.size)
    representative = list(examples("train[:100]", size, args.data_dir))
    test = list(examples("train[90%:91%]", size, args.data_dir))
    floating, quantized = convert(args.model, representative)
    original = evaluate(floating, test, args.threads)
    optimized = evaluate(quantized, test, args.threads)
    print(json.dumps({
        "float32": original, "int8": optimized,
        "speedup": original["median_ms"] / optimized["median_ms"],
        "accuracy_delta_pp": 100 * (optimized["top1_accuracy"] - original["top1_accuracy"]),
    }, indent=2))


if __name__ == "__main__":
    main()
