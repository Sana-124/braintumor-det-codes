import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import cv2
from keras.models import load_model
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Load the trained model
model = load_model('BrainTumor10Epochs.keras')
print('Model loaded. Check http://127.0.0.1:5000/')
# Function to map class number to result
def get_className(classNo):
    if classNo == 0:
        return "No brain tumor"  # No brain tumor
    elif classNo == 1:
        return "brain tumor detected"  # Brain tumor present

# Function to process the uploaded image and get the result
def getResult(img):
    # Read and process the image
    image = cv2.imread(img)
    image = Image.fromarray(image, 'RGB')
    image = image.resize((64, 64))  # Resize to match model input
    image = np.array(image)
    input_img = np.expand_dims(image, axis=0)  # Add batch dimension

    # Normalize the image if the model was trained with normalized images
    input_img = input_img.astype('float32') / 255.0

    # Get the model's prediction (probabilities for each class)
    predictions = model.predict(input_img)

    # If it's binary classification, use threshold to decide class
    if predictions[0] > 0.5:
        return 1  # Brain tumor detected
    else:
        return 0  # No brain tumor

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        f = request.files['file']

        # Save the uploaded file
        basepath = os.path.dirname(__file__)
        file_path = os.path.join(basepath, 'uploads', secure_filename(f.filename))
        f.save(file_path)

        # Get the result from the model prediction
        value = getResult(file_path)
        
        # Get the class name ("Yes" or "No")
        result = get_className(value)
        
        # Return the result as a simple response
        return result
    return None

if __name__ == '__main__':
    app.run(debug=True)
