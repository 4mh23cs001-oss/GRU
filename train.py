import numpy as np
import pickle
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping
from model import build_gru_model
import os

def train_model():
    print("Loading processed data...")
    X_train = np.load('processed_data/X_train.npy')
    X_test = np.load('processed_data/X_test.npy')
    y_train = np.load('processed_data/y_train.npy')
    y_test = np.load('processed_data/y_test.npy')
    
    with open('processed_data/tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    
    with open('processed_data/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
        
    vocab_size = tokenizer.num_words
    max_len = X_train.shape[1]
    num_classes = len(le.classes_)
    
    print(f"Vocab size: {vocab_size}, Max len: {max_len}, Num classes: {num_classes}")
    
    model = build_gru_model(vocab_size, 128, max_len, num_classes)
    
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        epochs=15, # Reduced for speed, target accuracy might take longer
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop]
    )
    
    print("Saving model...")
    model.save('resume_gru_model.h5')
    
    # Plot results
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    
    plt.savefig('training_history.png')
    print("Training finished. Plots saved to 'training_history.png'")

if __name__ == "__main__":
    train_model()
