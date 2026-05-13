import os
import pandas as pd
import numpy as np
import joblib
from src.data_loader import load_dataset
from src.preprocessor import Preprocessor
from src.models import train_with_tuning
from src.evaluator import evaluate_models, plot_feature_importance
import matplotlib.pyplot as plt
import seaborn as sns

def generate_sample_data(file_path):
    """
    Generates a synthetic dataset similar to the UCI Student Dropout dataset.
    """
    print("Generating synthetic dataset...")
    np.random.seed(42)
    n_samples = 4424
    
    data = {
        'Marital status': np.random.randint(1, 7, n_samples),
        'Application mode': np.random.randint(1, 19, n_samples),
        'Application order': np.random.randint(0, 10, n_samples),
        'Course': np.random.randint(1, 18, n_samples),
        'Daytime/evening attendance': np.random.randint(0, 2, n_samples),
        'Previous qualification': np.random.randint(1, 18, n_samples),
        'Previous qualification (grade)': np.random.uniform(95, 200, n_samples),
        'Nationality': np.random.randint(1, 22, n_samples),
        'Mother\'s qualification': np.random.randint(1, 35, n_samples),
        'Father\'s qualification': np.random.randint(1, 35, n_samples),
        'Mother\'s occupation': np.random.randint(1, 47, n_samples),
        'Father\'s occupation': np.random.randint(1, 47, n_samples),
        'Admission grade': np.random.uniform(95, 200, n_samples),
        'Displaced': np.random.randint(0, 2, n_samples),
        'Educational special needs': np.random.randint(0, 2, n_samples),
        'Debtor': np.random.randint(0, 2, n_samples),
        'Tuition fees up to date': np.random.randint(0, 2, n_samples),
        'Gender': np.random.randint(0, 2, n_samples),
        'Scholar applicant': np.random.randint(0, 2, n_samples),
        'Age at enrollment': np.random.randint(17, 70, n_samples),
        'International': np.random.randint(0, 2, n_samples),
        'Curricular units 1st sem (credited)': np.random.randint(0, 20, n_samples),
        'Curricular units 1st sem (enrolled)': np.random.randint(0, 26, n_samples),
        'Curricular units 1st sem (evaluations)': np.random.randint(0, 45, n_samples),
        'Curricular units 1st sem (approved)': np.random.randint(0, 26, n_samples),
        'Curricular units 1st sem (grade)': np.random.uniform(0, 19, n_samples),
        'Curricular units 1st sem (without evaluations)': np.random.randint(0, 12, n_samples),
        'Curricular units 2nd sem (credited)': np.random.randint(0, 20, n_samples),
        'Curricular units 2nd sem (enrolled)': np.random.randint(0, 33, n_samples),
        'Curricular units 2nd sem (evaluations)': np.random.randint(0, 33, n_samples),
        'Curricular units 2nd sem (approved)': np.random.randint(0, 20, n_samples),
        'Curricular units 2nd sem (grade)': np.random.uniform(0, 19, n_samples),
        'Curricular units 2nd sem (without evaluations)': np.random.randint(0, 12, n_samples),
        'Unemployment rate': np.random.uniform(7, 17, n_samples),
        'Inflation rate': np.random.uniform(-1, 4, n_samples),
        'GDP': np.random.uniform(-4, 4, n_samples),
        'Target': np.random.choice(['Dropout', 'Enrolled', 'Graduate'], n_samples, p=[0.32, 0.18, 0.50])
    }
    
    # Inject some correlations for realistic modeling
    df = pd.DataFrame(data)
    # Dropout usually correlates with tuition fees, grades and age
    df.loc[df['Tuition fees up to date'] == 0, 'Target'] = np.random.choice(['Dropout', 'Enrolled'], len(df[df['Tuition fees up to date'] == 0]), p=[0.8, 0.2])
    df.loc[df['Curricular units 2nd sem (approved)'] < 2, 'Target'] = np.random.choice(['Dropout', 'Graduate'], len(df[df['Curricular units 2nd sem (approved)'] < 2]), p=[0.9, 0.1])
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"Sample data saved to {file_path}")

def perform_eda(df, output_dir='figures'):
    """
    Generates exploratory data analysis graphs.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Class Distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Target', data=df, palette='viridis')
    plt.title('Distribution of Student Status')
    plt.savefig(f'{output_dir}/class_distribution.png')
    plt.close()
    
    # 2. Tuition fee vs dropout
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Tuition fees up to date', hue='Target', data=df)
    plt.title('Tuition Fees status vs Dropout')
    plt.savefig(f'{output_dir}/tuition_vs_dropout.png')
    plt.close()

    # 3. Age vs dropout
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='Age at enrollment', hue='Target', multiple='stack', bins=30)
    plt.title('Age at Enrollment vs Dropout')
    plt.savefig(f'{output_dir}/age_vs_dropout.png')
    plt.close()
    
    # 4. Correlation Heatmap
    plt.figure(figsize=(15, 12))
    # Select numeric columns for correlation
    temp_df = df.copy()
    temp_df['Target_Enc'] = pd.factorize(temp_df['Target'])[0]
    corr = temp_df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr, cmap='RdBu_r', annot=False)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/correlation_heatmap.png')
    plt.close()

def main():
    data_path = 'data/dataset.csv'
    models_dir = 'models'
    figures_dir = 'figures'
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    
    # Step 1: Data Preparation
    if not os.path.exists(data_path):
        generate_sample_data(data_path)
    
    df = load_dataset(data_path)
    
    # Step 2: EDA
    print("Performing EDA...")
    perform_eda(df, figures_dir)
    
    # Step 3: Preprocessing
    print("Preprocessing data...")
    preprocessor = Preprocessor()
    X_train, X_test, y_train, y_test, scaler, le = preprocessor.prepare_data(df)
    
    # Step 4: Training
    print("Training models (this may take a while)...")
    best_models = train_with_tuning(X_train, y_train)
    
    # Step 5: Evaluation
    print("Evaluating models...")
    results = evaluate_models(best_models, X_test, y_test, figures_dir)
    print("\nModel Evaluation Results:")
    print(results)
    
    # Step 6: Feature Importance (using XGBoost as example)
    if 'XGBoost' in best_models:
        plot_feature_importance(best_models['XGBoost'], df.drop('Target', axis=1).columns, figures_dir)
    
    # Step 7: Saving the Best Model (XGBoost by requirement)
    final_model = best_models.get('XGBoost')
    if final_model:
        joblib.dump(final_model, f'{models_dir}/student_dropout_model.pkl')
        joblib.dump(scaler, f'{models_dir}/scaler.pkl')
        joblib.dump(le, f'{models_dir}/label_encoder.pkl')
        print(f"Models saved successfully in {models_dir}/")

if __name__ == "__main__":
    main()
