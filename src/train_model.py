import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Paths
train_dir = "../data/train"
val_dir = "../data/val"  # optional, if you have validation data

# Basic parameters
IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 10

# 🌱 Data augmentation & normalization
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2  # Split training set 80/20 automatically
)

# Create train/validation datasets
train_ds = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset="training"
)

val_ds = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset="validation"
)

# 📸 Number of classes
num_classes = len(train_ds.class_indices)
print("✅ Classes detected:", train_ds.class_indices)

# 🧠 Load pretrained MobileNetV2 (exclude top classification layer)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # freeze base layers for transfer learning

# 🧩 Build model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

# ⚙️ Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 🚀 Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# 💾 Save model
os.makedirs("../models", exist_ok=True)
model.save("../models/plant_disease_model.h5")
print("✅ Model saved successfully at: ../models/plant_disease_model.h5")

# 📊 Optional: Plot accuracy/loss
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training Accuracy")
plt.legend()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training Loss")
plt.legend()
plt.show()
 