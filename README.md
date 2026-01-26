# 📈 LSTM High-Frequency Stock Classification Project

A deep learning pipeline for predicting stock equity codes from high-frequency limit order book sequences — featuring multi-layer LSTM with categorical embeddings and Random Forest-based feature selection. The model processes 100-timestep order book snapshots to classify stocks, achieving 70.12% F1-score across multiple equity categories.

## 🎯 Key Features

- **🔄 Multi-Layer LSTM for Sequential Pattern Recognition**

  Implemented multi-layer LSTM architecture that processes 100-timestep order book sequences to capture temporal dependencies in high-frequency trading data. The hierarchical layer structure enables progressive feature abstraction, achieving 70.12% F1-score in multi-class stock classification.

- **🎯 Random Forest Feature Selection**

  Applied tree-based importance ranking to identify the most predictive market signals from engineered features. This automated selection eliminates redundant information while preserving distinguishing characteristics, reducing dimensionality without sacrificing classification performance.

- **🎨 Categorical Embedding for Market Events**

  Integrated learned embeddings to transform discrete market events into continuous vector representations. This approach discovers latent patterns that fixed encoding methods cannot capture, enabling the model to leverage contextual similarities in trading activities.

- **📊 Adaptive Training Pipeline**

  Developed training workflow with adaptive learning rate scheduling and early stopping mechanisms. The pipeline dynamically adjusts optimization based on performance trends, ensuring efficient convergence while maintaining generalization capability.


## 📁 Project Structure

```bash
LSTM-high-frequency-stock-classification-project/
├── LSTM_high-frequency_stock_classification.ipynb  # Complete pipeline: EDA, feature engineering, LSTM training
├── X_train_N1UvY30.csv                             # Training features (order book sequences)
├── X_test_m4HAPAP.csv                              # Test features (order book sequences)
├── y_train_or6m3Ta.csv                             # Training labels (equity codes)
├── y_random_cfm.csv                                # Random baseline predictions
├── best.pth                                        # Best model checkpoint
├── predictions.csv                                 # Final model predictions on test set
└── README.md                                       # Project documentation
```

## 🛠 Tech Stack

- **Deep Learning**: PyTorch, torch.nn.LSTM, torch.nn.Embedding

- **Data Processing**: NumPy, Pandas, scikit-learn

- **Feature Selection**: Random Forest, SelectFromModel

- **Visualization**: Matplotlib, Seaborn

## 📈 Performance Metrics

| Metric   | Value  |
| -------- | ------ |
| F1 Score | 70.12% |
