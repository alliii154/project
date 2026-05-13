# Predicting Student Dropout Rate Using Machine Learning

This project is aimed at predicting student dropout and academic success using various machine learning models. It is based on the UCI "Predict students' dropout and academic success" dataset.

## Project Structure

```
student-dropout-project/
│
├── data/               # Dataset (CSV)
├── figures/            # Generated EDA and evaluation graphs
├── models/             # Saved trained models and scalers
├── notebook/           # (Optional) Jupyter notebooks for research
├── src/                # Modular source code
│   ├── data_loader.py  # Loading and validation
│   ├── preprocessor.py # Scaling, SMOTE, encoding
│   ├── models.py       # ML Model configuration & tuning
│   └── evaluator.py    # Metric calculation & plotting
├── app.py              # Streamlit Web Application
├── main.py             # Full Pipeline execution (Train -> Eval -> Save)
├── requirements.txt    # Python dependencies
└── README.md
```

## Features
- **Data Loading**: Handles CSV validation and loading.
- **EDA**: Generates distribution graphs, correlation heatmaps, and trend analysis.
- **Preprocessing**: Implements Label Encoding, SMOTE for class balancing, and Standard Scaling.
- **Models**: Includes Logistic Regression, Random Forest, SVM, and XGBoost.
- **Hyperparameter Tuning**: Uses GridSearchCV with 5-fold CV.
- **Evaluation**: Compares models using Accuracy, Precision, Recall, F1, and ROC-AUC.
- **Streamlit App**: Interactive web interface for predictions.

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train and Evaluate
Run the main pipeline to generate figures and save the best model:
```bash
python main.py
```

### 3. Launch Web App
Run the Streamlit application:
```bash
streamlit run app.py
```

## Expected Performance
The **XGBoost** model typically performs best with:
- Accuracy: ~91%
- Improved recall for the "Dropout" class thanks to SMOTE.

## Tech Stack
- Python, Pandas, Numpy, Scikit-learn, XGBoost, Imbalanced-learn, Matplotlib, Seaborn, Streamlit, Joblib.
