import tensorflow as tf
import os

print('Starting model generation...')
os.makedirs('data', exist_ok=True)

# Load a base model (MobileNetV2) and set it to 96x96 pixels
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=True,
    weights='imagenet'
)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(base_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save it
output_path = 'data/model.tflite'
with open(output_path, 'wb') as f:
    f.write(tflite_model)

print(f'SUCCESS! Model saved to {output_path}')
print(f'File size: {len(tflite_model) / 1024:.2f} KB')
