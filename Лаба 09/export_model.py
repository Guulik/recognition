from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2

model = mobilenet_v2.MobileNetV2(weights="imagenet", input_shape=(224, 224, 3))


@tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)])
def predict(images):
    return model(images, training=False)


if __name__ == "__main__":
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [predict.get_concrete_function()], model)
    root = Path(__file__).resolve().parent
    (root / "baseline.tflite").write_bytes(converter.convert())
    predictions = mobilenet_v2.decode_predictions(np.eye(1000, dtype=np.float32), top=1)
    (root / "labels.txt").write_text(
        "\n".join(prediction[0][1] for prediction in predictions) + "\n", encoding="utf-8")
