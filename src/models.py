from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

def get_models():
    """
    Returns a dictionary of models and their hyperparameter grids for tuning.
    """
    return {
        'Logistic Regression': {
            'model': LogisticRegression(max_iter=1000, random_state=42),
            'params': {
                'C': [0.1, 1, 10]
            }
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [None, 10, 20]
            }
        },
        'SVM': {
            'model': SVC(kernel='rbf', probability=True, random_state=42),
            'params': {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto']
            }
        },
        'XGBoost': {
            'model': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        }
    }

def train_with_tuning(X_train, y_train):
    """
    Trains multiple models using GridSearchCV and 5-fold CV.
    """
    models_config = get_models()
    best_models = {}
    
    for name, config in models_config.items():
        print(f"Tuning {name}...")
        grid = GridSearchCV(
            config['model'], 
            config['params'], 
            cv=5, 
            scoring='f1_macro', 
            n_jobs=-1
        )
        grid.fit(X_train, y_train)
        best_models[name] = grid.best_estimator_
        print(f"Best params for {name}: {grid.best_params_}")
        
    return best_models
