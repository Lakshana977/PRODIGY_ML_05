"""Task-05: Recognise food in a photo and estimate its calories.

Train and evaluate:   python food_calories.py
Check your own photo: python food_calories.py photo.jpg 2   (2 = servings)
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from tensorflow import keras

DATA_URL = ("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/"
            "main/data/pizza_steak_sushi_20_percent.zip")
WEIGHTS_URL = ("https://github.com/fchollet/deep-learning-models/releases/"
               "download/v0.6/mobilenet_1_0_224_tf_no_top.h5")

# Rough typical values. Real calories depend on recipe and portion size.
CALORIES = {
    "pizza": (285, "1 slice"),
    "steak": (270, "100 g"),
    "sushi": (250, "6 pieces"),
}
CLASSES = sorted(CALORIES)


def download(url):
    path = Path(url.split("/")[-1])
    if not path.exists():
        print(f"Downloading {path}...")
        urllib.request.urlretrieve(url, path)
    return path


def load_images(paths):
    images = [keras.utils.img_to_array(keras.utils.load_img(p, target_size=(224, 224)))
              for p in paths]
    return keras.applications.mobilenet.preprocess_input(np.array(images))


def main():
    if not Path("data").exists():
        with zipfile.ZipFile(download(DATA_URL)) as z:
            z.extractall("data")

    # MobileNet, pre-trained on ImageNet, turns each image into features
    extractor = keras.applications.MobileNet(
        input_shape=(224, 224, 3), include_top=False, pooling="avg", weights=None
    )
    extractor.load_weights(download(WEIGHTS_URL))

    def features(paths):
        return extractor.predict(load_images(paths), verbose=0)

    train_paths = sorted(Path("data/train").rglob("*.jpg"))
    test_paths = sorted(Path("data/test").rglob("*.jpg"))
    y_train = [p.parent.name for p in train_paths]
    y_test = [p.parent.name for p in test_paths]

    model = LogisticRegression(max_iter=2000, C=0.1)
    model.fit(features(train_paths), y_train)

    if len(sys.argv) > 1:
        probabilities = model.predict_proba(features([sys.argv[1]]))[0]
        food = model.classes_[probabilities.argmax()]
        servings = float(sys.argv[2]) if len(sys.argv) > 2 else 1
        calories, unit = CALORIES[food]
        print(f"Food: {food} ({probabilities.max():.0%} confidence)")
        print(f"Estimated calories: {calories * servings:.0f} kcal "
              f"({servings:g} x {unit})")
        return

    predictions = model.predict(features(test_paths))
    print(f"Accuracy: {accuracy_score(y_test, predictions):.1%}")
    print(classification_report(y_test, predictions))

    ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=CLASSES)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)

    chosen = np.random.default_rng(42).choice(len(test_paths), 8, replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(12, 7))
    for ax, i in zip(axes.flat, chosen):
        food = predictions[i]
        calories, unit = CALORIES[food]
        ax.imshow(keras.utils.load_img(test_paths[i], target_size=(224, 224)))
        ax.set_title(f"Predicted: {food} (actual: {y_test[i]})\n"
                     f"~{calories} kcal per {unit}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("sample_predictions.png", dpi=120)


if __name__ == "__main__":
    main()
