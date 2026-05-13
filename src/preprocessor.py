import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

class Preprocessor:
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.smote = SMOTE(random_state=42)

    def prepare_data(self, df):
        """
        Implements Label Encoding for target, Train-Test Split, and Scaling.
        """
        # Encode Target (Dropout, Enrolled, Graduate)
        df['Target'] = self.label_encoder.fit_transform(df['Target'])
        
        X = df.drop('Target', axis=1)
        y = df['Target']
        
        # Train Test Split (80/20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        
        # Apply SMOTE only on training data to avoid data leakage
        X_train_res, y_train_res = self.smote.fit_resample(X_train, y_train)
        
        # Standard Scaling
        X_train_scaled = self.scaler.fit_transform(X_train_res)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train_res, y_test, self.scaler, self.label_encoder
