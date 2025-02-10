"""
explore_data.py - quick EDA on the plantvillage dataset

generates some plots showing class distribution and sample images
run this before training to get a feel for the data
"""

import os
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from collections import Counter

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "plantvillage")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def count_images():
    """count images per class"""
    counts = {}
    for class_name in sorted(os.listdir(DATA_DIR)):
        class_path = os.path.join(DATA_DIR, class_name)
        if os.path.isdir(class_path):
            n = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            counts[class_name] = n
    return counts


def plot_class_distribution(counts):
    """bar chart of images per class"""
    # make names shorter for the plot
    short_names = []
    for name in counts.keys():
        parts = name.split("___")
        if len(parts) == 2:
            short = f"{parts[0]}\n{parts[1].replace('_', ' ')}"
        else:
            short = name.replace("_", " ")
        short_names.append(short)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(counts)), list(counts.values()), color=plt.cm.Set3(np.linspace(0, 1, len(counts))))
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Number of Images')
    ax.set_title('PlantVillage Dataset - Class Distribution')
    ax.grid(axis='y', alpha=0.3)
    
    # add counts on top of bars
    for bar, count in zip(bars, counts.values()):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                str(count), ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "class_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"saved class distribution plot to {save_path}")


def plot_sample_images(counts):
    """show random samples from each class"""
    classes = list(counts.keys())
    n_classes = len(classes)
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flat
    
    for i, class_name in enumerate(classes):
        if i >= 12:  # only show first 12
            break
        
        class_path = os.path.join(DATA_DIR, class_name)
        imgs = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # pick a random image
        random.seed(42 + i)
        img_name = random.choice(imgs)
        img = Image.open(os.path.join(class_path, img_name))
        
        axes[i].imshow(img)
        # clean up the name
        display_name = class_name.replace("___", " - ").replace("_", " ")
        axes[i].set_title(display_name, fontsize=8)
        axes[i].axis('off')
    
    plt.suptitle('Sample Images from Each Class', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "sample_images.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"saved sample images to {save_path}")


def main():
    print("PlantVillage Dataset - Exploratory Data Analysis")
    print("=" * 50)
    
    counts = count_images()
    
    total = sum(counts.values())
    print(f"\nTotal images: {total}")
    print(f"Number of classes: {len(counts)}")
    print(f"\nImages per class:")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    
    print(f"\nMin: {min(counts.values())} | Max: {max(counts.values())} | Avg: {total/len(counts):.0f}")
    
    plot_class_distribution(counts)
    plot_sample_images(counts)
    
    print("\ndone! check results/plots/ for the generated figures")


if __name__ == "__main__":
    main()
