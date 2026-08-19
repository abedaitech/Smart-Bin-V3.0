import cv2
import numpy as np
import time

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

MODEL_PATH = 'data/model.tflite'
LABEL_PATH = 'data/labels.txt'
INPUT_WIDTH = 96
INPUT_HEIGHT = 96

# Load labels
try:
    with open(LABEL_PATH, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
    print(f'Loaded labels: {labels}')
except:
    labels = ['background', 'person']
    print('Using default labels: background, person')

# Load TFLite model
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print(f'Model expects input shape: {input_details[0]["shape"]}')

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Error: Could not open webcam.')
    exit()

print("Press 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Preprocess image to 96x96 RGB (Expected by MobileNetV2)
    resized = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
    
    # Convert BGR (OpenCV default) to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize from 0-255 to -1.0 to 1.0 (MobileNet expects this)
    input_data = np.array(rgb, dtype=np.float32)
    input_data = (input_data / 127.5) - 1.0
    
    # Add the Batch dimension -> (1, 96, 96, 3)
    input_data = np.expand_dims(input_data, axis=0)

    # 2. Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])

    # 3. Get result
    person_score = output_data[0][1] # Index 1 is 'person'
    label_text = f'Person: {person_score:.2f}'
    color = (0, 255, 0) if person_score > 0.5 else (0, 0, 255)

    # 4. Visualize
    cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow('PC TFLite Test', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
