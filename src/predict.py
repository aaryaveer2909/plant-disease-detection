"""
predict.py - run inference on a single image

usage: python src/predict.py path/to/leaf_image.jpg
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras

IMG_SIZE = 128
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "resnet50_finetuned.keras")
CLASSES_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "class_names.json")


def load_and_preprocess(img_path):
    """load image and resize to what the model expects"""
    img = keras.utils.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # add batch dim
    return img_array


def predict(img_path):
    if not os.path.exists(img_path):
        print(f"error: cant find image at {img_path}")
        sys.exit(1)
    
    if not os.path.exists(MODEL_PATH):
        print(f"error: model not found at {MODEL_PATH}")
        print("run train.py first to generate the model")
        sys.exit(1)
    
    # load class names
    with open(CLASSES_PATH) as f:
        class_names = json.load(f)
    
    # load model
    print("loading model...")
    model = keras.models.load_model(MODEL_PATH)
    
    # preprocess and predict
    img = load_and_preprocess(img_path)
    preds = model.predict(img, verbose=0)
    
    # get top 3 predictions
    top3_idx = np.argsort(preds[0])[-3:][::-1]
    
    print(f"\nPredictions for: {img_path}")
    print("-" * 50)
    for i, idx in enumerate(top3_idx):
        name = class_names[idx].replace("___", " - ").replace("_", " ")
        conf = preds[0][idx] * 100
        print(f"  {i+1}. {name}: {conf:.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python src/predict.py <image_path>")
        sys.exit(1)
    
    predict(sys.argv[1])
