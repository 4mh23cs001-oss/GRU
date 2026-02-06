from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, SpatialDropout1D, Dropout

def build_gru_model(vocab_size, embedding_dim, max_len, num_classes):
    """
    Builds a GRU model for text classification.
    """
    model = Sequential([
        Embedding(vocab_size, embedding_dim, input_length=max_len),
        SpatialDropout1D(0.2),
        GRU(128, dropout=0.2, recurrent_dropout=0.2),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # Test model building
    model = build_gru_model(vocab_size=10000, embedding_dim=128, max_len=500, num_classes=24)
    model.summary()
