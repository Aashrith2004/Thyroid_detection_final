"""
ANN (Artificial Neural Network) training script for Thyroid Disorder Detection.
Replaces Random Forest with a multi-layer perceptron (MLP) classifier.
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks


# =====================================================
# HYPERPARAMETERS
# =====================================================
HIDDEN_LAYERS = [64, 32, 16]      # Neurons per hidden layer
ACTIVATION = "relu"
OUTPUT_ACTIVATION = "softmax"
OPTIMIZER = "adam"
LEARNING_RATE = 0.001
BATCH_SIZE = 16
EPOCHS = 150
VALIDATION_SPLIT = 0.15
RANDOM_STATE = 42

# Early stopping
PATIENCE = 20
MIN_DELTA = 0.001


# =====================================================
# ANN WRAPPER (sklearn-compatible interface)
# =====================================================
class ANNClassifier:
    """
    Wrapper to provide sklearn-like predict/predict_proba interface
    for the Keras model, so the Streamlit app works without changes.
    """

    def __init__(self, keras_model, label_encoder):
        self.keras_model = keras_model
        self.label_encoder = label_encoder
        self.classes_ = label_encoder.classes_

    def predict(self, X):
        proba = self.keras_model.predict(X, verbose=0)
        indices = np.argmax(proba, axis=1)
        return self.label_encoder.inverse_transform(indices)

    def predict_proba(self, X):
        return self.keras_model.predict(X, verbose=0)


# =====================================================
# BUILD MODEL
# =====================================================
def build_model(input_dim, num_classes):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(HIDDEN_LAYERS[0], activation=ACTIVATION),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(HIDDEN_LAYERS[1], activation=ACTIVATION),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(HIDDEN_LAYERS[2], activation=ACTIVATION),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation=OUTPUT_ACTIVATION),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# =====================================================
# MAIN
# =====================================================
def main():
    # Load dataset
    data = pd.read_csv("thyroid_dataset.csv")
    X = data.drop("class", axis=1)
    y = data["class"]

    # Encode sex
    if data["sex"].dtype == "object":
        data["sex"] = data["sex"].map({"M": 0, "F": 1})
        X = data.drop("class", axis=1)

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=RANDOM_STATE
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build model
    input_dim = X_train.shape[1]
    num_classes = len(label_encoder.classes_)
    model = build_model(input_dim, num_classes)

    # Callbacks
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        restore_best_weights=True,
        verbose=1,
    )

    # Train
    print("Training ANN...")
    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=VALIDATION_SPLIT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1,
    )

    # Wrap for sklearn interface
    ann_model = ANNClassifier(model, label_encoder)

    # Evaluate
    y_pred = ann_model.predict(X_test_scaled)
    y_pred_encoded = label_encoder.transform(y_pred)

    acc = accuracy_score(y_test, label_encoder.transform(y_pred))
    print("\n" + "=" * 50)
    print("ACCURACY:", f"{acc * 100:.2f}%")
    print("=" * 50)
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_encoded))
    print("\nClassification Report:\n", classification_report(y_test, y_pred_encoded, target_names=label_encoder.classes_))

    # Save
    with open("ml_model.pkl", "wb") as f:
        pickle.dump(ann_model, f)
    with open("ml_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("\nModel and scaler saved as 'ml_model.pkl' and 'ml_scaler.pkl'")
    print("\n--- TECHNICAL SPECIFICATION ---")
    print("Architecture: Input(7) -> Dense(64, ReLU) -> BN -> Dropout(0.3)")
    print("           -> Dense(32, ReLU) -> BN -> Dropout(0.2)")
    print("           -> Dense(16, ReLU) -> Dropout(0.2) -> Dense(3, Softmax)")
    print("Optimizer: Adam, lr=0.001")
    print("Loss: Sparse Categorical Crossentropy")
    print("Epochs: max 150 (early stopping, patience=20)")
    print("Batch size: 16")
    print("Validation split: 15%")


if __name__ == "__main__":
    main()
