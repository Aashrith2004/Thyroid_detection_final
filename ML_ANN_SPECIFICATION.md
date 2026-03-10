# ML Model – ANN Technical Specification

## Architecture (Layers)

| Layer | Type | Units/Size | Activation |
|-------|------|------------|------------|
| 0 | Input | 7 (features) | — |
| 1 | Dense | 64 | ReLU |
| 2 | BatchNormalization | — | — |
| 3 | Dropout | 0.3 | — |
| 4 | Dense | 32 | ReLU |
| 5 | BatchNormalization | — | — |
| 6 | Dropout | 0.2 | — |
| 7 | Dense | 16 | ReLU |
| 8 | Dropout | 0.2 | — |
| 9 | Dense (Output) | 3 | Softmax |

**Total layers:** 4 dense layers (3 hidden + 1 output) + BatchNorm + Dropout

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Hidden layer sizes | [64, 32, 16] |
| Activation (hidden) | ReLU |
| Output activation | Softmax |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 16 |
| Max epochs | 150 |
| Validation split | 15% |
| Early stopping patience | 20 |
| Early stopping min_delta | 0.001 |
| Dropout rates | 0.3, 0.2, 0.2 |

---

## Training Configuration

- **Loss function:** Sparse Categorical Crossentropy  
- **Metric:** Accuracy  
- **Train/test split:** 80% / 20%  
- **Early stopping:** Restores best weights when validation loss stops improving  

---

## Accuracy

Run the training script to obtain the final test accuracy:

```bash
python generate_ml_model_ann.py
```

The script prints **Test Accuracy** and a classification report at the end. Observed accuracy: **100.00%** (with early stopping around epoch 51).

---

## Technical Terms

| Term | Definition |
|------|------------|
| **ANN** | Artificial Neural Network – a model of interconnected nodes (neurons) organized in layers |
| **Dense layer** | Fully connected layer where every input connects to every output neuron |
| **ReLU** | Rectified Linear Unit – activation function: max(0, x) |
| **Softmax** | Output activation that converts logits to class probabilities (sum = 1) |
| **BatchNormalization** | Normalizes layer inputs to stabilize training |
| **Dropout** | Randomly sets a fraction of neurons to zero during training to reduce overfitting |
| **Adam** | Adaptive Moment Estimation – optimizer that adapts learning rates per parameter |
| **Sparse Categorical Crossentropy** | Loss for integer class labels (no one-hot encoding) |
| **Early stopping** | Stops training when validation metric stops improving |
| **StandardScaler** | Z-score normalization: (x - mean) / std per feature |
