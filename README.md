# QT-2.1 — Quantum ML Disease Gene Classification

Hybrid Quantum-Classical model to classify cancer type from gene expression data,
compared against a classical baseline (Random Forest).

## 1. VS Code Setup

### Step 1 — Install Python extension
VS Code-ல `Ctrl+Shift+X` → "Python" (by Microsoft) extension install பண்ணுங்க.

### Step 2 — Open this folder in VS Code
```
File → Open Folder → quantum-gene-classifier
```

### Step 3 — Create virtual environment
Terminal open பண்ணுங்க (`Ctrl+` ` `) இதுல run பண்ணுங்க:

```bash
python -m venv venv
```

Activate பண்ணுங்க:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

VS Code கீழ வலது side "Select Interpreter" popup வரும் → அந்த `venv` interpreter-ஐ select பண்ணுங்க.

### Step 4 — Install packages
```bash
pip install -r requirements.txt
```
(இது 5-10 நிமிடம் ஆகலாம், PennyLane + PyTorch install ஆகும்)

### Step 5 — Dataset போடுங்க
Kaggle-ல **"Gene expression cancer RNA-Seq"** dataset download பண்ணி,
`data.csv` மற்றும் `labels.csv` இரண்டையும் இந்த project-oda `data/` folder-க்குள் போடுங்க.

Dataset இல்லைனாலும் பரவாயில்லை — கீழ code-ல automatic-ஆ **synthetic dataset** generate
பண்ணி test பண்ணலாம், முதல்ல pipeline வேலை செய்யுதான்னு check பண்ண.

### Step 6 — Run பண்ணுங்க
```bash
python src/main.py
```

## 2. Project Structure

```
quantum-gene-classifier/
├── data/                   ← உங்க data.csv, labels.csv இங்க போடுங்க
├── src/
│   ├── data_preprocessing.py   ← load, PCA, normalize, split
│   ├── classical_model.py      ← Random Forest baseline
│   ├── quantum_model.py        ← PennyLane hybrid quantum classifier
│   └── main.py                 ← எல்லாத்தையும் run பண்ணுது
├── outputs/                ← accuracy plots, confusion matrix இங்க save ஆகும்
├── requirements.txt
└── README.md
```

## 3. Flow (என்ன நடக்குது main.py ல)

1. Data load → PCA-ல 6,000+ genes → 6 features-ஆ reduce
2. Classical Random Forest train → baseline accuracy
3. Quantum hybrid model (PennyLane) train → quantum accuracy
4. இரண்டையும் compare பண்ணி table + graph output
5. Feature importance graph (explainability)
6. எல்லாம் `outputs/` folder-ல save ஆகும் — report/PPT-க்கு நேரடியா எடுத்துக்கலாம்

## 4. Report-க்கு என்ன Use பண்றது

- `outputs/comparison.png` → Classical vs Quantum accuracy bar chart
- `outputs/confusion_matrix.png` → Model performance visual
- `outputs/feature_importance.png` → Explainability section-க்கு
- Terminal-ல print ஆகும் metrics table → Results section-க்கு
