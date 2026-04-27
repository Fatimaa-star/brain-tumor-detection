from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("model.h5")

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Prediction function
def predict_tumor(img_path):
    img = image.load_img(img_path, target_size=(150,150))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)/255

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        return "Tumor Detected"
    else:
        return "No Tumor Detected"

# Home route
@app.route('/', methods=['GET', 'POST'])
def home():
    result = ""

    if request.method == 'POST':
        file = request.files['file']
        path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(path)

        result = predict_tumor(path)

    return render_template('index.html', result=result)

if __name__ == "__main__":
    app.run(debug=True)