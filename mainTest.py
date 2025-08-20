import cv2
from keras.models import load_model
from PIL import Image
import numpy as np

# Load the trained model
model = load_model('BrainTumor10Epochs.keras')

# Read the input image
image = cv2.imread('C:\\Users\\kjith\\OneDrive\\Desktop\\Asuran\\brain tumor detection\\pred\\pred2.jpg')

# Convert the image to PIL format for resizing
img = Image.fromarray(image)

# Resize the image to 64x64 (adjust the size to what your model expects)
img = img.resize((64, 64))

# Convert the image to a numpy array
img = np.array(img)

# Ensure the image is in the correct shape for the model
img = np.expand_dims(img, axis=0)  # Add batch dimension
img = img.astype('float32') / 255.0  # Normalize if needed (depending on your model)

# Get the model's prediction (returns probabilities for each class)
predictions = model.predict(img)

# If it's a binary classification problem (e.g., tumor vs. no tumor)
# Use a threshold (e.g., 0.5) to decide the class label
if predictions[0] > 0.5:
    print("Yesss")
else:
    print("Nooo")

# For multi-class classification (if your model has more than 2 classes), you would use:
# predicted_class = np.argmax(predictions, axis=-1)
# print("Predicted class:", predicted_class)
