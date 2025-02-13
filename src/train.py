"""
train.py - main training script for plant disease classification

trains both a custom CNN and a ResNet50 transfer learning model,
then compares their performance. saves the best model + plots.

usage: python src/train.py
"""

import os
import sys
import json
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# --- config ---
IMG_SIZE = 128  # smaller to keep memory manageable
BATCH_SIZE = 32
EPOCHS_CUSTOM = 15
EPOCHS_TRANSFER = 10
SEED = 42
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "plantvillage")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

for d in [RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_data():
    """load images using keras image_dataset_from_directory. splits 80/10/10"""
    
    print(f"loading data from {DATA_DIR}")
    
    train_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )
    
    val_test_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )
    
    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"found {num_classes} classes: {class_names}")
    
    # split val_test into val and test (50/50 of the 20%)
    val_size = len(val_test_ds) // 2
    val_ds = val_test_ds.take(val_size)
    test_ds = val_test_ds.skip(val_size)
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds, test_ds, class_names, num_classes


def get_augmentation_layer():
    """data augmentation - nothing too crazy, just the standard stuff"""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.15),
    ], name="data_augmentation")


def build_custom_cnn(num_classes):
    """
    simple CNN from scratch - 3 conv blocks + dense layers
    not gonna win any competitions but its a decent baseline
    """
    augmentation = get_augmentation_layer()
    
    model = keras.Sequential([
        layers.InputLayer(input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        augmentation,
        layers.Rescaling(1./255),
        
        # block 1
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # block 2
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # block 3
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # classifier
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ], name="custom_cnn")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_resnet_model(num_classes):
    """
    transfer learning with ResNet50 pretrained on imagenet
    freeze the base, add our own classifier on top
    """
    augmentation = get_augmentation_layer()
    
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # freeze base model weights
    base_model.trainable = False
    
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = augmentation(inputs)
    x = keras.applications.resnet50.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs, name="resnet50_transfer")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def fine_tune_resnet(model, train_ds, val_ds):
    """
    unfreeze the last few layers of resnet and train with a really small lr
    this usually squeezes out a few more % of accuracy
    """
    base = model.layers[2]  # the resnet layer (index 2 in functional model)
    base.trainable = True
    
    # only fine-tune the last 15 layers
    for layer in base.layers[:-15]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        EarlyStopping(patience=4, restore_best_weights=True, monitor='val_accuracy'),
        ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-7)
    ]
    
    print("\n--- fine-tuning resnet (unfreezing last 15 layers) ---")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        callbacks=callbacks
    )
    
    return history


def plot_training_history(history, model_name, save_path):
    """plot accuracy and loss curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(history.history['accuracy'], label='train', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='val', linewidth=2)
    ax1.set_title(f'{model_name} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(history.history['loss'], label='train', linewidth=2)
    ax2.plot(history.history['val_loss'], label='val', linewidth=2)
    ax2.set_title(f'{model_name} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"saved training plot to {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """plot confusion matrix heatmap"""
    cm = confusion_matrix(y_true, y_pred)
    
    short_names = [n.replace('___', '\n').replace('_', ' ') for n in class_names]
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=short_names, yticklabels=short_names)
    plt.title('Confusion Matrix - ResNet50 Transfer Learning')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"saved confusion matrix to {save_path}")


def plot_comparison(custom_acc, resnet_acc, resnet_ft_acc, save_path):
    """bar chart comparing the three approaches"""
    models = ['Custom CNN', 'ResNet50\n(frozen)', 'ResNet50\n(fine-tuned)']
    accs = [custom_acc, resnet_acc, resnet_ft_acc]
    colors = ['#2196F3', '#FF9800', '#4CAF50']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(models, accs, color=colors, width=0.5, edgecolor='black', linewidth=0.5)
    
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=13)
    
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Model Comparison - Plant Disease Detection', fontsize=14)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"saved comparison plot to {save_path}")


def plot_sample_predictions(model, test_ds, class_names, save_path):
    """show a grid of sample predictions"""
    images, labels = next(iter(test_ds))
    preds = model.predict(images, verbose=0)
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for i, ax in enumerate(axes.flat):
        if i >= len(images):
            break
        img = images[i].numpy().astype('uint8')
        true_label = class_names[np.argmax(labels[i])]
        pred_label = class_names[np.argmax(preds[i])]
        confidence = np.max(preds[i]) * 100
        
        ax.imshow(img)
        color = 'green' if true_label == pred_label else 'red'
        ax.set_title(f'True: {true_label.split("___")[-1]}\nPred: {pred_label.split("___")[-1]} ({confidence:.0f}%)',
                     fontsize=9, color=color)
        ax.axis('off')
    
    plt.suptitle('Sample Predictions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"saved sample predictions to {save_path}")


def evaluate_model(model, test_ds, class_names):
    """get predictions and compute metrics"""
    y_true = []
    y_pred = []
    
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    accuracy = np.mean(y_true == y_pred) * 100
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    return accuracy, y_true, y_pred, report


def main():
    print("=" * 60)
    print("Plant Disease Detection - CNN Training Pipeline")
    print("=" * 60)
    
    train_ds, val_ds, test_ds, class_names, num_classes = load_data()
    
    results = {}
    
    # ========== 1. Custom CNN ==========
    print("\n" + "=" * 60)
    print("Training Custom CNN from scratch...")
    print("=" * 60)
    
    custom_model = build_custom_cnn(num_classes)
    custom_model.summary()
    
    custom_callbacks = [
        EarlyStopping(patience=4, restore_best_weights=True, monitor='val_accuracy'),
        ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-6)
    ]
    
    custom_history = custom_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_CUSTOM,
        callbacks=custom_callbacks
    )
    
    custom_acc, _, _, custom_report = evaluate_model(custom_model, test_ds, class_names)
    print(f"\nCustom CNN Test Accuracy: {custom_acc:.2f}%")
    
    plot_training_history(custom_history, "Custom CNN", os.path.join(PLOTS_DIR, "custom_cnn_training.png"))
    results['custom_cnn'] = {'accuracy': round(custom_acc, 2), 'report': custom_report}
    
    # free memory before loading resnet
    del custom_model
    gc.collect()
    tf.keras.backend.clear_session()
    
    # ========== 2. ResNet50 Transfer Learning ==========
    print("\n" + "=" * 60)
    print("Training ResNet50 (Transfer Learning)...")
    print("=" * 60)
    
    # reload data (cleared session)
    train_ds, val_ds, test_ds, class_names, num_classes = load_data()
    
    resnet_model = build_resnet_model(num_classes)
    resnet_model.summary()
    
    resnet_callbacks = [
        EarlyStopping(patience=4, restore_best_weights=True, monitor='val_accuracy'),
        ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-7),
    ]
    
    resnet_history = resnet_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_TRANSFER,
        callbacks=resnet_callbacks
    )
    
    resnet_acc, _, _, resnet_report = evaluate_model(resnet_model, test_ds, class_names)
    print(f"\nResNet50 (frozen) Test Accuracy: {resnet_acc:.2f}%")
    
    plot_training_history(resnet_history, "ResNet50 Transfer Learning", os.path.join(PLOTS_DIR, "resnet50_training.png"))
    results['resnet50_frozen'] = {'accuracy': round(resnet_acc, 2), 'report': resnet_report}
    
    # ========== 3. Fine-tune ResNet50 ==========
    print("\n" + "=" * 60)
    print("Fine-tuning ResNet50...")
    print("=" * 60)
    
    ft_history = fine_tune_resnet(resnet_model, train_ds, val_ds)
    
    ft_acc, y_true, y_pred, ft_report = evaluate_model(resnet_model, test_ds, class_names)
    print(f"\nResNet50 (fine-tuned) Test Accuracy: {ft_acc:.2f}%")
    
    plot_training_history(ft_history, "ResNet50 Fine-tuned", os.path.join(PLOTS_DIR, "resnet50_finetuned_training.png"))
    results['resnet50_finetuned'] = {'accuracy': round(ft_acc, 2), 'report': ft_report}
    
    # save model
    resnet_model.save(os.path.join(MODELS_DIR, "resnet50_finetuned.keras"))
    print(f"saved fine-tuned model")
    
    # ========== plots ==========
    plot_confusion_matrix(y_true, y_pred, class_names, os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plot_comparison(custom_acc, resnet_acc, ft_acc, os.path.join(PLOTS_DIR, "model_comparison.png"))
    plot_sample_predictions(resnet_model, test_ds, class_names, os.path.join(PLOTS_DIR, "sample_predictions.png"))
    
    # save class names
    with open(os.path.join(MODELS_DIR, "class_names.json"), 'w') as f:
        json.dump(class_names, f, indent=2)
    
    # ========== final summary ==========
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Custom CNN:              {custom_acc:.2f}%")
    print(f"ResNet50 (frozen):       {resnet_acc:.2f}%")
    print(f"ResNet50 (fine-tuned):   {ft_acc:.2f}%")
    print("=" * 60)
    
    # save results
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    serializable = json.loads(json.dumps(results, default=convert))
    with open(os.path.join(RESULTS_DIR, "results.json"), 'w') as f:
        json.dump(serializable, f, indent=2)
    
    print(f"\nall results saved to {RESULTS_DIR}/")
    print("done!")


if __name__ == "__main__":
    main()
