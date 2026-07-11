# QT-2.1 — Quantum ML Disease Gene Classification

A hybrid Quantum-Classical Machine Learning project for cancer type classification using gene expression (RNA-Seq) data. This project compares the performance of a Quantum Neural Network (PennyLane + PyTorch) with a Classical Random Forest classifier.

---

## Features

- Gene expression data preprocessing
- PCA-based dimensionality reduction
- Classical Random Forest baseline
- Hybrid Quantum Neural Network
- Performance comparison
- Confusion Matrix
- Feature Importance Visualization

---

## Technologies Used

- Python 3.x
- PennyLane
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- Matplotlib

---

## Project Structure

```
quantum-gene-classifier/
│
├── data/
│   ├── data.csv
│   └── labels.csv
│
├── models/
│
├── outputs/
│
├── src/
│   ├── data_preprocessing.py
│   ├── classical_model.py
│   ├── quantum_model.py
│   ├── predict.py
│   └── main.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/sudhakar200724-hub/Quantum-Gene-Classifier.git
```

Go to the project directory

```bash
cd Quantum-Gene-Classifier
```

Create a virtual environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required packages

```bash
pip install -r requirements.txt
```

---

## Dataset

Download the **Gene Expression Cancer RNA-Seq** dataset from Kaggle.

Place the following files inside the `data/` directory:

- data.csv
- labels.csv

---

## Run the Project

```bash
python src/main.py
```

---

## Workflow

1. Load gene expression dataset
2. Preprocess the data
3. Apply PCA for dimensionality reduction
4. Train Random Forest classifier
5. Train Hybrid Quantum Neural Network
6. Compare both models
7. Generate performance visualizations

---

## Outputs

The following files are generated inside the `outputs/` folder:

- comparison.png
- confusion_matrix_classical.png
- confusion_matrix_quantum.png
- feature_importance.png

---

## Results

The project compares:

- Classical Random Forest Accuracy
- Hybrid Quantum Model Accuracy

Performance metrics and visualizations are generated automatically.

---

## Future Improvements

- Multi-class Quantum Classification
- Real Quantum Hardware Execution
- Hyperparameter Optimization
- Explainable AI Integration

---

## Author

Sudhakar

GitHub:
https://github.com/sudhakar200724-hub