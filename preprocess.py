import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# Download stopwords
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    """
    Basic text cleaning: lowercase, remove punctuation, remove digits, remove stopwords.
    """
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    
    # Remove stopwords
    text = ' '.join([word for word in text.split() if word not in STOPWORDS])
    return text

def preprocess_data(file_path, max_vocab=10000, max_len=500):
    """
    Loads data, cleans text, tokenizes, pads sequences, and encodes labels.
    """
    print("Loading data...")
    df = pd.read_csv(file_path)
    
    # We'll use 'Resume_str' as the input text and 'Category' as labels
    print("Cleaning text...")
    df['cleaned_resume'] = df['Resume_str'].apply(clean_text)
    
    print("Encoding labels...")
    label_encoder = LabelEncoder()
    df['Category_Encoded'] = label_encoder.fit_transform(df['Category'])
    
    print("Tokenizing text...")
    tokenizer = Tokenizer(num_words=max_vocab, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['cleaned_resume'])
    sequences = tokenizer.texts_to_sequences(df['cleaned_resume'])
    
    print("Padding sequences...")
    padded_sequences = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
    
    # Split the data
    X = padded_sequences
    y = df['Category_Encoded'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test, tokenizer, label_encoder

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, tokenizer, le = preprocess_data('c:/GRU/Resume/Resume.csv')
    
    # Save objects for model training and future inference
    os.makedirs('processed_data', exist_ok=True)
    with open('processed_data/tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    with open('processed_data/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
        
    np.save('processed_data/X_train.npy', X_train)
    np.save('processed_data/X_test.npy', X_test)
    np.save('processed_data/y_train.npy', y_train)
    np.save('processed_data/y_test.npy', y_test)
    
    print("Preprocessing complete. Files saved in 'processed_data/'")
