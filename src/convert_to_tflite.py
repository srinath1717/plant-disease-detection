import tensorflow as tf
import os

# Path to your trained model (.h5)
model_path = "../models/plant_disease_model.h5"
tflite_model_path = "../models/plant_disease_model.tflite"

# 🔹 Load the Keras model
model = tf.keras.models.load_model(model_path)
print("✅ Loaded model:", model_path)

# 🔹 Convert to TensorFlow Lite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # optional: reduces size
tflite_model = converter.convert()

# 🔹 Save the .tflite file
os.makedirs("../models", exist_ok=True)
with open(tflite_model_path, "wb") as f:
    f.write(tflite_model)

print("✅ TFLite model saved successfully at:", tflite_model_path)

# 🔹 Optional: check size
print(f"📦 TFLite model size: {os.path.getsize(tflite_model_path)/1024:.2f} KB")
