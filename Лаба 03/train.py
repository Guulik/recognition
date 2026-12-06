import argparse
import csv
import json
from pathlib import Path

import keras_tuner
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers

SIZE = 96
SEED = 17


def split_data(batch_size, data_dir):
    datasets = tfds.load("cats_vs_dogs", as_supervised=True, data_dir=data_dir,
                         split=["train[:80%]", "train[80%:90%]", "train[90%:]"])

    def resize(image, label):
        return tf.image.resize(image, (SIZE, SIZE), antialias=True), label

    result = []
    for index, data in enumerate(datasets):
        if index == 0:
            data = data.shuffle(768, seed=SEED)
        result.append(data.map(resize, num_parallel_calls=tf.data.AUTOTUNE)
                      .batch(batch_size).prefetch(tf.data.AUTOTUNE))
    return result


def build_model(filters=32, dropout=0.0, lr=.001, augmentation=False):
    inputs = keras.Input((SIZE, SIZE, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    if augmentation:
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(.08)(x)
    for width in (filters, filters * 2):
        x = layers.Conv2D(width, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(filters * 4, 3, activation="relu", name="last_conv")(x)
    x = layers.GlobalAveragePooling2D()(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    model = keras.Model(inputs, layers.Dense(2, activation="softmax")(x))
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model


def search_model(hp):
    return build_model(
        filters=hp.Choice("filters", [24, 32, 48]),
        dropout=hp.Choice("dropout", [.2, .35]),
        lr=hp.Choice("learning_rate", [.0003, .001]),
        augmentation=True,
    )


def export_predictions(model, test, output):
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "label", "p_cat", "p_dog"])
        index = 0
        for images, labels in test:
            for label, (cat, dog) in zip(labels.numpy(), model(images, training=False).numpy()):
                writer.writerow([index, int(label), float(cat), float(dog)])
                index += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.epochs, args.trials, args.batch_size) < 1:
        parser.error("epochs, trials and batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)
    train, validation, test = split_data(args.batch_size, args.data_dir)

    tuner = keras_tuner.RandomSearch(
        search_model, objective="val_accuracy", max_trials=args.trials,
        seed=SEED, directory=str(args.output / "tuner"), project_name="cats_vs_dogs",
        overwrite=True,
    )
    tuner.search(train, validation_data=validation, epochs=args.epochs)
    config = tuner.get_best_hyperparameters(1)[0]
    scores = {"best_hyperparameters": config.values}
    builds = {"baseline": build_model, "tuned": lambda: search_model(config)}
    for name, make_model in builds.items():
        keras.utils.set_random_seed(SEED)
        model = make_model()
        history = model.fit(train, validation_data=validation, epochs=args.epochs,
                            callbacks=[keras.callbacks.TensorBoard(
                                log_dir=str(args.output / "logs" / name))])
        scores[name] = {"validation_accuracy": history.history["val_accuracy"],
                        "test": model.evaluate(test, verbose=0, return_dict=True)}
        model.save(args.output / f"{name}.keras")
        if name == "tuned":
            model.export(args.output / "tuned_savedmodel")
        export_predictions(model, test, args.output / f"{name}.csv")

    (args.output / "metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
