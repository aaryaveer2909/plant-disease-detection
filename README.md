# Plant Disease Detection using CNNs

Image classification system that identifies plant diseases from leaf images using convolutional neural networks. Built with TensorFlow/Keras, comparing a custom CNN against ResNet50 transfer learning.

![Model Comparison](results/plots/model_comparison.png)

## Dataset

Using a subset of the [PlantVillage dataset](https://www.tensorflow.org/datasets/catalog/plant_village) — 10,760 images across 12 classes covering diseases in apples, corn, cherries, grapes, and blueberries.

![Class Distribution](results/plots/class_distribution.png)

## Models

### Custom CNN
Simple 3-block CNN built from scratch as a baseline:
- 3 convolutional blocks (32 → 64 → 128 filters) with batch normalization
- Global average pooling + dense classifier
- Data augmentation (flips, rotations, zoom)

### ResNet50 Transfer Learning
Pretrained ResNet50 with a custom classification head:
- **Frozen phase:** Train only the classifier head on top of frozen ResNet features
- **Fine-tuning:** Unfreeze the last 15 layers and train with a small learning rate (1e-5)

## Results

| Model | Test Accuracy |
|-------|:---:|
| Custom CNN | 94.92% |
| ResNet50 (frozen) | 95.96% |
| ResNet50 (fine-tuned) | **96.52%** |

The custom CNN actually performed surprisingly well. Transfer learning gave a solid improvement, and fine-tuning squeezed out a bit more. Most misclassifications happen between visually similar corn diseases (Cercospora leaf spot vs Northern Leaf Blight), which makes sense since those are hard to tell apart even by eye.

![Confusion Matrix](results/plots/confusion_matrix.png)

![Sample Predictions](results/plots/sample_predictions.png)

## Project Structure

```
plant-disease-detection/
├── data/
│   └── plantvillage/          # dataset (not included in repo)
├── models/
│   ├── resnet50_finetuned.keras
│   └── class_names.json
├── notebook/
│   └── plant_disease_cnn.ipynb  # full walkthrough notebook
├── results/
│   ├── plots/                 # training curves, confusion matrix, etc.
│   └── results.json           # accuracy numbers
├── src/
│   ├── train.py               # main training script
│   ├── predict.py             # single image inference
│   └── explore_data.py        # EDA script
├── requirements.txt
└── README.md
```

## Setup

```bash
# clone the repo
git clone https://github.com/yourusername/plant-disease-detection.git
cd plant-disease-detection

# install dependencies
pip install -r requirements.txt

# download dataset (uses tensorflow_datasets)
python src/download_data.py

# run EDA
python src/explore_data.py

# train models
python src/train.py

# predict on a single image
python src/predict.py path/to/leaf_image.jpg
```

## Tech Stack
- Python 3.11
- TensorFlow / Keras
- ResNet50 (ImageNet pretrained)
- scikit-learn
- matplotlib / seaborn
- NumPy

## What I Learned
- Transfer learning is really effective even with smaller image sizes — ResNet50 features transfer well to plant disease classification
- Data augmentation is crucial for preventing overfitting, especially with the custom CNN
- Fine-tuning just the last few layers with a tiny learning rate consistently improves over a fully frozen base
- The hardest cases are visually similar diseases on the same plant species
