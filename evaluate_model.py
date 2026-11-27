import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image_dataset_from_directory
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

#Define test dataset path
test_path = "dataset/Test"

img_size = (150,150)
batch_size = 32

#Load your test dataset
test_data = image_dataset_from_directory(
    test_path,
    image_size=img_size,
    batch_size=batch_size,
    shuffle=False
)
#Get class names it will print Classes:['glioma', 'meningioma', 'notumor', 'pituitary']

class_names = test_data.class_names

print("Classes:", class_names)

#Load trained model
model = load_model("models/model.h5")

#Evaluate model accuracy
loss, accuracy = model.evaluate(test_data)

print("Test Accuracy:", accuracy * 100)
#Get predictions for detailed analysis
y_true = []
y_pred = []


for images, labels in test_data:

    predictions = model.predict(images)

    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())

    y_pred.extend(predicted_labels)

#Generate performance report
print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names
    )
)

#Generate confusion matrix
print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_true,
        y_pred
    )
)