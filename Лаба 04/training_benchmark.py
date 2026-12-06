import argparse
import json
from statistics import median
from time import perf_counter

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 17
MODES = (
    "baseline", "large_batch", "cyclic_lr", "early_stopping",
    "progressive_sampling", "progressive_augmentation", "progressive_resize",
)


def model_for_run():
    model = keras.Sequential([
        keras.Input(shape=(None, None, 3)), layers.Rescaling(1 / 255),
        layers.Conv2D(24, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(48, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling2D(), layers.Dense(10),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def batches(images, labels, size, batch, augment=False):
    def transform(image, label):
        image = tf.image.resize(image, (size, size))
        return (tf.image.random_flip_left_right(image) if augment else image), label

    return tf.data.Dataset.from_tensor_slices((images, labels)).map(transform).batch(batch)


def run(mode, train, validation, epochs):
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    model = model_for_run()
    images, labels = train
    batch = 128 if mode == "large_batch" else 32
    final_data = batches(images, labels, 64, batch, augment=True)
    validation_data = batches(*validation, 64, batch)
    callback = []
    if mode == "cyclic_lr":
        callback.append(keras.callbacks.LearningRateScheduler(
            lambda epoch: .0003 + .0014 * (1 - abs((epoch % 4) / 2 - 1))))
    if mode == "early_stopping":
        callback.append(keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=2, restore_best_weights=True))

    first_epochs = epochs // 2
    first_data = None
    if mode == "progressive_sampling":
        first_data = batches(images[:len(images) // 2], labels[:len(labels) // 2], 64, batch, True)
    elif mode == "progressive_augmentation":
        first_data = batches(images, labels, 64, batch)
    elif mode == "progressive_resize":
        first_data = batches(images, labels, 32, batch, augment=True)

    start = perf_counter()
    completed = 0
    if first_data is not None:
        stage = model.fit(first_data, epochs=first_epochs, verbose=0)
        completed += len(stage.epoch)
    stage = model.fit(final_data, initial_epoch=completed, epochs=epochs,
                      validation_data=validation_data, callbacks=callback, verbose=0)
    elapsed = perf_counter() - start
    metrics = model.evaluate(validation_data, verbose=0, return_dict=True)
    return {"elapsed_s": elapsed, "epochs": completed + len(stage.epoch),
            "validation_accuracy": metrics["accuracy"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--mode", choices=MODES, action="append")
    args = parser.parse_args()
    if args.epochs < 2 or args.repeats < 1:
        parser.error("at least two epochs and one repeat required")
    (images, labels), _ = keras.datasets.cifar10.load_data()
    train = images[:4096], labels[:4096]
    validation = images[4096:5120], labels[4096:5120]
    modes = list(dict.fromkeys(("baseline", *(args.mode or MODES))))
    results = {mode: [] for mode in modes}
    for repeat in range(args.repeats):
        offset = repeat % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            results[mode].append(run(mode, train, validation, args.epochs))
    baseline = median(result["elapsed_s"] for result in results["baseline"])
    summaries = {}
    for mode, trials in results.items():
        duration = median(trial["elapsed_s"] for trial in trials)
        summaries[mode] = {"trials": trials, "median_s": duration,
                           "speedup": baseline / duration,
                           "median_accuracy": median(t["validation_accuracy"] for t in trials)}
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
