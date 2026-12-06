def load_dataset():
    from tensorflow.keras.datasets import cifar10

    names = ("airplane", "automobile", "bird", "cat", "deer",
             "dog", "frog", "horse", "ship", "truck")
    return cifar10.load_data(), names
