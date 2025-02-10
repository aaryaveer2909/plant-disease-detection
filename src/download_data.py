"""
quick script to grab the plantvillage dataset and organize it into folders
using tensorflow_datasets since its easier than messing with kaggle api
"""

import tensorflow_datasets as tfds
import os
import numpy as np
from PIL import Image
from collections import Counter

SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "plantvillage")

def download_and_save():
    print("downloading plantvillage dataset... this might take a bit")
    
    ds, info = tfds.load("plant_village", with_info=True, as_supervised=True)
    
    # get class names
    class_names = info.features['label'].names
    print(f"found {len(class_names)} classes")
    
    # save class names for later
    names_path = os.path.join(os.path.dirname(SAVE_DIR), "class_names.txt")
    with open(names_path, "w") as f:
        for name in class_names:
            f.write(name + "\n")
    
    counts = Counter()
    
    # iterate through the dataset and save images
    for i, (image, label) in enumerate(ds['train']):
        label_idx = label.numpy()
        class_name = class_names[label_idx]
        
        class_dir = os.path.join(SAVE_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        img = Image.fromarray(image.numpy())
        img.save(os.path.join(class_dir, f"{class_name}_{counts[class_name]:04d}.jpg"))
        counts[class_name] += 1
        
        if (i + 1) % 5000 == 0:
            print(f"  saved {i+1} images so far...")
    
    print(f"\ndone! saved {sum(counts.values())} images total")
    print(f"classes: {len(counts)}")
    for cls, cnt in sorted(counts.items()):
        print(f"  {cls}: {cnt}")

if __name__ == "__main__":
    download_and_save()
