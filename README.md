# GRU Resume Classifier

## Project Overview
This is an end-to-end deep learning project that classifies resumes into different categories using a GRU (Gated Recurrent Unit) neural network. The project includes data preprocessing, model training, and a Flask web application for making predictions.

## Project Structure
```
GRU/
├── app.py                      # Flask web application
├── model.py                    # GRU model architecture
├── train.py                    # Model training script
├── predict.py                  # Prediction utilities
├── preprocess.py               # Data preprocessing script
├── resume_gru_model.h5         # Trained model weights
├── training_history.png        # Training visualization
├── test_request.json           # Sample API request
├── templates/
│   └── index.html              # Web UI
├── data/                       # Raw resume dataset
└── processed_data/             # Preprocessed data and tokenizer
    ├── X_train.npy
    ├── X_test.npy
    ├── y_train.npy
    ├── y_test.npy
    ├── tokenizer.pkl
    └── label_encoder.pkl
```

## Features
- **GRU Neural Network**: Uses a GRU-based architecture for sequence classification
- **Text Preprocessing**: Tokenization and sequence padding for resume text
- **Web Interface**: Beautiful, modern Flask web application with premium UI
- **REST API**: JSON-based API for programmatic access
- **Visualization**: Training history plots and performance metrics

## Requirements
```
tensorflow>=2.10.0
keras>=2.10.0
flask>=2.3.0
numpy>=1.23.0
pandas>=1.5.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
```

## Installation

1. **Clone or extract the project**
   ```bash
   cd GRU
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Model
To train the model from scratch:
```bash
python train.py
```

This will:
- Load and preprocess the resume data
- Train the GRU model
- Save the trained model as `resume_gru_model.h5`
- Generate training history visualization

### Running the Web Application
To start the Flask web server:
```bash
python app.py
```

Then open your browser and navigate to:
```
http://localhost:5000
```

### Making Predictions

**Via Web Interface:**
1. Open http://localhost:5000
2. Paste resume text in the text area
3. Click "Classify Resume"
4. View the predicted category

**Via API:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @test_request.json
```

**Via Python:**
```python
from predict import predict_resume

resume_text = "Your resume text here..."
prediction = predict_resume(resume_text)
print(f"Predicted Category: {prediction}")
```

## Model Architecture
- **Embedding Layer**: Converts text tokens to dense vectors
- **GRU Layer**: 128 units with dropout for sequence processing
- **Dense Layers**: Fully connected layers with dropout
- **Output Layer**: Softmax activation for multi-class classification

## Dataset
The model is trained on a resume dataset containing various job categories. The data is preprocessed to:
- Remove special characters and noise
- Tokenize text into sequences
- Pad sequences to uniform length
- Encode labels for classification

## Performance
The model achieves good accuracy on resume classification tasks. Training history and metrics are visualized in `training_history.png`.

## API Endpoints

### POST /predict
Classify a resume text.

**Request:**
```json
{
  "resume_text": "Your resume text here..."
}
```

**Response:**
```json
{
  "category": "Data Science",
  "confidence": 0.95
}
```

## Files Description

- **app.py**: Flask application with routes for web UI and API
- **model.py**: Defines the GRU model architecture
- **train.py**: Training script with data loading and model training
- **predict.py**: Prediction functions for inference
- **preprocess.py**: Data preprocessing and cleaning utilities
- **resume_gru_model.h5**: Saved trained model
- **templates/index.html**: Premium web interface with modern design

## Customization

### Modifying the Model
Edit `model.py` to change the architecture:
- Adjust GRU units
- Add more layers
- Change dropout rates
- Modify embedding dimensions

### Updating the UI
Edit `templates/index.html` to customize:
- Colors and styling
- Layout and components
- Animations and effects

## Troubleshooting

**Issue: Model not found**
- Ensure `resume_gru_model.h5` exists
- Run `train.py` to train a new model

**Issue: Preprocessed data missing**
- Run `preprocess.py` to generate processed data
- Check `processed_data/` directory

**Issue: Port already in use**
- Change the port in `app.py`
- Or kill the process using port 5000

## License
This project is for educational purposes.

## Author
Built with Antigravity AI Assistant

## Version
1.0.0 - February 2026
