import os
import librosa
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
# Load dataset
labels = ['belly_pain', 'burping', 'discomfort', 'hungry', 'tired']
# Directory containing audio files
audio_dir = r'C:\Users\Swathisudha\OneDrive\Desktop\Hybrid Model\donateacry_corpus'
# Initialize lists to hold features and labels
features = []
labels = []

# Process each audio file
for file_name in os.listdir(audio_dir):
    if file_name.endswith('.wav'):  # Adjust based on your audio file format
        file_path = os.path.join(audio_dir, file_name)
        mfccs_mean = extract_features(file_path)
        features.append(mfccs_mean)

        # Assuming the label is part of the file name, e.g., 'cry_1.wav', 'cry_2.wav'
        label = file_name.split('_')[0]
        labels.append(label)

# Convert features and labels to numpy arrays
X = np.array(features)
y = np.array(labels)

# Now you have your full dataset in X (features) and y (labels)
# You can use them for further analysis or model training
print("Features shape:", X.shape)
print("Labels shape:", y.shape)
def extract_audio_features(audio_path):
    # Load the audio file using librosa
    y, sr = librosa.load(audio_path, sr=None)  # sr=None retains original sampling rate

    # Extract MFCC (Mel Frequency Cepstral Coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    # Extract Chroma features
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    # Extract Spectral Contrast
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    # Normalize the features to have zero mean and unit variance
    mfcc = (mfcc - np.mean(mfcc)) / np.std(mfcc)
    chroma = (chroma - np.mean(chroma)) / np.std(chroma)
    spectral_contrast = (spectral_contrast - np.mean(spectral_contrast)) / np.std(spectral_contrast)

    # Combine the features into one array
    features = np.vstack([mfcc, chroma, spectral_contrast])

    # Return features as (time_steps, feature_dim) format
    return features.T
    # Load and preprocess MNIST data (or any other dataset)
# Here, we'll simulate a scenario with image sequences, so we'll treat MNIST images as time steps.
from keras.datasets import mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
# Preprocessing: Normalize images and reshape them into sequences (e.g., for RNN)
x_train = np.expand_dims(x_train, axis=-1)  # Add channel dimension
x_test = np.expand_dims(x_test, axis=-1)

# Normalize pixel values to [0, 1]
x_train, x_test = x_train / 255.0, x_test / 255.0

# Reshape for RNN: Suppose each image is a sequence of rows (28 time steps, each row has 28 features)
x_train = x_train.reshape((-1, 28, 28))  # Shape: (num_samples, time_steps, features)
x_test = x_test.reshape((-1, 28, 28))

# Model: CNN + RNN
model = models.Sequential()

# CNN layers for feature extraction
model.add(layers.Conv1D(32, kernel_size=3, activation='relu', input_shape=(28, 28)))
model.add(layers.MaxPooling1D(pool_size=2))
model.add(layers.Conv1D(64, kernel_size=3, activation='relu'))
model.add(layers.MaxPooling1D(pool_size=2))

# RNN layers for temporal processing
model.add(layers.LSTM(128, return_sequences=False))

# Fully connected layers
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(10, activation='softmax'))  # For classification task

# Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(x_train, y_train, epochs=5, batch_size=64, validation_data=(x_test, y_test))

# Evaluate the model on the test data
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc}")
# New code for performance metrics
# Generate predictions
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Now you can use y_pred_classes to generate the classification report
print("Classification Report:\n", classification_report(y_test, y_pred_classes))
precision = precision_score(y_test, y_pred_classes, average='weighted')
recall = recall_score(y_test, y_pred_classes, average='weighted')
f1 = f1_score(y_test, y_pred_classes, average='weighted')

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")


# Plot training & validation accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.show()

# Plot training & validation loss
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()

