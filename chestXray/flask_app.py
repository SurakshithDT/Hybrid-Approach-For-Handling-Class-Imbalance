
from flask import Flask, request, render_template, redirect, url_for, send_file
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import os
import matplotlib.pyplot as plt

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'

# Load your models
hybrid_model = load_model('models/hybrid_model.h5')
dd_model = load_model('models/densenet_model.h5')

# Ensure the upload folder exists
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

def preprocess_image(image_path):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(320, 320))
    img = tf.keras.preprocessing.image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0
    return img

@app.route('/')
def upload_file():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Preprocess the image
        img = preprocess_image(file_path)
        
        # Make predictions using both models
        hybrid_preds = hybrid_model.predict(img)
        densenet_preds = dd_model.predict(img)
        
        # Define your disease classes
        disease_classes = ["Disease1", "Disease2", ..., "Disease14"]
        
        # Combine and threshold predictions
        hybrid_results = (hybrid_preds > 0.5).astype(int)
        densenet_results = (densenet_preds > 0.5).astype(int)
        
        # Plot the results
        fig, ax = plt.subplots(figsize=(10, 6))
        bar_width = 0.35
        index = np.arange(len(disease_classes))

        bar1 = plt.bar(index, hybrid_results[0], bar_width, label='Hybrid Model')
        bar2 = plt.bar(index + bar_width, densenet_results[0], bar_width, label='DenseNet Model')

        plt.xlabel('Disease Classes')
        plt.ylabel('Prediction')
        plt.title('Disease Prediction Comparison')
        plt.xticks(index + bar_width / 2, disease_classes, rotation=90)
        plt.legend()

        plt.tight_layout()
        graph_path = os.path.join(app.config['UPLOAD_FOLDER'], 'prediction.png')
        plt.savefig(graph_path)
        
        return send_file(graph_path, mimetype='image/png')

if __name__ == "__main__":
    app.run(debug=True)
