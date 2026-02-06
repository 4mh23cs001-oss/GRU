from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import string
from nltk.corpus import stopwords
import nltk
import os

# Download stopwords
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))

app = Flask(__name__)

# Load model and assets
MODEL_PATH = 'resume_gru_model.h5'
TOKENIZER_PATH = 'processed_data/tokenizer.pkl'
LE_PATH = 'processed_data/label_encoder.pkl'

# Pre-load to avoid latency on requests
model = load_model(MODEL_PATH)
with open(TOKENIZER_PATH, 'rb') as f:
    tokenizer = pickle.load(f)
with open(LE_PATH, 'rb') as f:
    le = pickle.load(f)

def clean_text(text):
    """
    Basic text cleaning (same as in preprocess.py).
    """
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    
    text = ' '.join([word for word in text.split() if word not in STOPWORDS])
    return text

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    resume_text = data.get('text', '')
    
    if not resume_text:
        return jsonify({'error': 'No text provided'}), 400
        
    # Preprocess
    cleaned_text = clean_text(resume_text)
    seq = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(seq, maxlen=500, padding='post', truncating='post')
    
    # Predict
    pred = model.predict(padded)
    class_idx = np.argmax(pred)
    category = le.inverse_transform([class_idx])[0]
    confidence = float(pred[0][class_idx])
    
    return jsonify({
        'category': category,
        'confidence': round(confidence, 4)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5001)
