import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import string
from nltk.corpus import stopwords
import nltk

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
    
    stop_words = set(stopwords.words('english'))
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

def predict_category(text, model_path='resume_gru_model.h5', tokenizer_path='processed_data/tokenizer.pkl', le_path='processed_data/label_encoder.pkl'):
    # Load assets
    model = load_model(model_path)
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)
    with open(le_path, 'rb') as f:
        le = pickle.load(f)
        
    # Preprocess input
    cleaned_text = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(seq, maxlen=500, padding='post', truncating='post')
    
    # Predict
    pred = model.predict(padded)
    class_idx = np.argmax(pred)
    category = le.inverse_transform([class_idx])[0]
    confidence = pred[0][class_idx]
    
    return category, confidence

if __name__ == "__main__":
    print("Testing inference with sample resumes...")
    
    samples = [
        "I am a software engineer with 5 years of experience in Python, Java, and Machine Learning. I have worked on several deep learning projects using TensorFlow.",
        "Experienced HR Professional with a focus on recruitment, talent acquisition, and employee relations. skilled in streamlining hiring processes.",
        "Certified Public Accountant (CPA) with expertise in auditing, financial reporting, and tax compliance for multinational corporations."
    ]
    
    for i, sample in enumerate(samples):
        category, conf = predict_category(sample)
        print(f"\nSample {i+1}:")
        print(f"Text: {sample[:100]}...")
        print(f"Predicted Category: {category} (Confidence: {conf:.2f})")
