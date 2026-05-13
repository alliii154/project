import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
import numpy as np
import pandas as pd
import os

def evaluate_models(models, X_test, y_test, output_dir='figures'):
    """
    Evaluates models using multiple metrics and generates comparison charts.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    results = []
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        
        # ROC-AUC (Handling Multi-class)
        try:
            auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
        except:
            auc = 0
            
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'ROC-AUC': auc
        })
        
        # Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix: {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(f'{output_dir}/cm_{name.lower().replace(" ", "_")}.png')
        plt.close()

    results_df = pd.DataFrame(results)
    
    # Comparison Bar Chart
    results_df.set_index('Model').plot(kind='bar', figsize=(12, 6))
    plt.title('Model Performance Comparison')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_comparison.png')
    plt.close()
    
    return results_df

def plot_feature_importance(model, feature_names, output_dir='figures'):
    """
    Generates feature importance graph for tree-based models (XGBoost/Random Forest).
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]  # Top 10
        
        plt.figure(figsize=(10, 6))
        plt.title('Top 10 Important Features')
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Relative Importance')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/feature_importance.png')
        plt.close()
