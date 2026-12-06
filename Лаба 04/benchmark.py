import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import tensorflow as tf


def resize(image):
    return tf.saturate_cast(tf.math.round(tf.image.resize(image, (64, 64))), tf.uint8)


def prepare_files(images, root, shard_size=256):
    normal, resized, shards = [], [], []
    for index, image in enumerate(images):
        path = root / f"raw-{index:05d}.png"
        resized_path = root / f"resized-{index:05d}.png"
        tf.io.write_file(str(path), tf.io.encode_png(image))
        tf.io.write_file(str(resized_path), tf.io.encode_png(resize(image)))
        normal.append(str(path))
        resized.append(str(resized_path))
    for start in range(0, len(normal), shard_size):
        path = root / f"images-{start:05d}.tfrecord"
        with tf.io.TFRecordWriter(str(path)) as writer:
            for image_path in normal[start:start + shard_size]:
                writer.write(Path(image_path).read_bytes())
        shards.append(str(path))
    return normal, resized, shards


def pipeline(normal, resized, shards, mode, batch_size):
    if mode == "tfrecord":
        data = tf.data.TFRecordDataset(shards)
    elif mode == "interleave":
        data = tf.data.Dataset.from_tensor_slices(shards).interleave(
            tf.data.TFRecordDataset, cycle_length=4, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        data = tf.data.Dataset.from_tensor_slices(resized if mode == "preresize" else normal)
        data = data.map(tf.io.read_file)

    def transform(data):
        image = tf.io.decode_png(data, channels=3)
        image = tf.ensure_shape(image, (64, 64, 3)) if mode == "preresize" else resize(image)
        return tf.cast(image, tf.float32) / 255

    parallel = tf.data.AUTOTUNE if mode == "parallel_map" else None
    data = data.map(transform, num_parallel_calls=parallel)
    if mode == "cache":
        data = data.cache()
    data = data.batch(batch_size)
    if mode == "prefetch":
        data = data.prefetch(tf.data.AUTOTUNE)
    return data


def benchmark(repeats, batch_size, root):
    (images, _), _ = tf.keras.datasets.cifar10.load_data()
    normal, resized, shards = prepare_files(images[:4096], root)
    tf.keras.utils.set_random_seed(17)
    model = tf.keras.Sequential([
        tf.keras.Input((64, 64, 3)), tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dense(10),
    ])

    @tf.function
    def infer(batch):
        return model(batch, training=False)

    def consume(dataset, predict):
        for batch in dataset:
            predict(batch).numpy()

    modes = ("baseline", "tfrecord", "interleave", "preresize", "parallel_map", "cache", "prefetch")
    variants = {name: (pipeline(normal, resized, shards, name, batch_size), infer)
                for name in modes}
    variants["eager"] = (variants["baseline"][0], lambda batch: model(batch, training=False))
    for dataset, predict in variants.values():
        consume(dataset, predict)
    timings = {name: [] for name in variants}
    names = list(variants)
    for repeat in range(repeats):
        offset = repeat % len(names)
        for name in names[offset:] + names[:offset]:
            start = perf_counter()
            consume(*variants[name])
            timings[name].append(perf_counter() - start)
    def compare(name, reference_name):
        runs = timings[name]
        reference = median(timings[reference_name])
        return {"reference": reference_name, "runs_s": runs, "median_s": median(runs),
                "speedup": reference / median(runs),
                "time_saved_pct": 100 * (1 - median(runs) / reference)}

    results = {name: compare(name, "tfrecord" if name == "interleave" else "baseline")
               for name in timings}
    results["graph_vs_eager"] = compare("baseline", "eager")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if min(args.repeats, args.batch_size) < 1:
        parser.error("repeats and batch size must be positive")
    with TemporaryDirectory(prefix="lab04-") as temp:
        print(json.dumps(benchmark(args.repeats, args.batch_size, Path(temp)), indent=2))
