import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Create models directory
if not os.path.exists('models'):
    os.makedirs('models')

# Load CLEANED data
print("Loading cleaned dataset...")
df = pd.read_csv('cleaned_eeg_data.csv')

# Define features and target
X = df.drop('eyeDetection', axis=1)
y = df['eyeDetection']

# Identify numeric and categorical columns
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Define TUNED models
models = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', C=0.5),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
    'SVM': SVC(probability=True, C=10.0, kernel='rbf', gamma='scale', random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=3, weights='distance')
}

# Results dictionary
results = {}

# Train and evaluate each model
for name, model in models.items():
    print(f"Training {name} (Tuned)...")
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', model)])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    
    # Save the pipeline
    joblib.dump(pipeline, f'models/{name.lower().replace(" ", "_")}.joblib')
    print(f"{name} Accuracy: {acc:.4f}")

# Save results comparison
joblib.dump(results, 'models/metrics.joblib')

# Determine best model
best_model = max(results, key=results.get)
print(f"\nBest Model: {best_model} with Accuracy: {results[best_model]:.4f}")
