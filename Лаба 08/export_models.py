from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "app/src/main/assets"


def export(alpha, path):
    model = mobilenet_v2.MobileNetV2(input_shape=(224, 224, 3), alpha=alpha, weights="imagenet")

    @tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)])
    def predict(image):
        return model(image, training=False)

    frozen = convert_variables_to_constants_v2(predict.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    path.write_bytes(converter.convert())


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    export(1.0, ASSETS / "baseline.tflite")
    export(0.75, ROOT / "latest.tflite")
    predictions = mobilenet_v2.decode_predictions(np.eye(1000, dtype=np.float32), top=1)
    labels = [prediction[0][1] for prediction in predictions]
    (ASSETS / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
