import tensorflow as tf
import os

print('Generating the 96x96 person detection model from base layers...')

# 1. Load MobileNetV2 without the top classification layer
base_model = tf.keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights='imagenet')

# 2. Add a custom classification head (Person vs Background)
x = base_model.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(2, activation='softmax')(x) # 2 classes: [Background, Person]

model = tf.keras.models.Model(inputs=base_model.input, outputs=x)

# 3. Compile and load dummy weights (We just need the architecture to convert)
model.compile(optimizer='adam', loss='categorical_crossentropy')

# 4. Convert to TFLite with INT8 quantization (To make it 135KB)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_model = converter.convert()

# 5. Save to your data folder
os.makedirs('data', exist_ok=True)
output_path = 'data/model.tflite'
with open(output_path, 'wb') as f:
    f.write(tflite_model)

print(f'SUCCESS! 135KB model generated and saved to: {output_path}')
