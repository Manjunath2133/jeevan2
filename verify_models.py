import joblib
import pandas as pd
import os

MODELS_DIR = 'models'

def test_predictions():
    # Load one model
    model = joblib.load(os.path.join(MODELS_DIR, 'random_forest.joblib'))
    
    # Sample data matching the enhanced dataset structure
    sample_data = {
        'AF3': 4329.23, 'AF4': 4393.85, 'F3': 4289.23, 'F4': 4280.51, 'F7': 4009.23, 
        'F8': 4635.9, 'FC5': 4148.21, 'FC6': 4211.28, 'T7': 4350.26, 'T8': 4238.46, 
        'P7': 4586.15, 'P8': 4222.05, 'O1': 4096.92, 'O2': 4641.03,
        'Age': 25, 'Gender': 'Male', 'Income_Level': 'Medium', 'Diet_Type': 'Vegetarian',
        'Sunlight_Exposure': 'High', 'Physical_Activity': 'Medium', 'Vitamin_Intake': 'Medium',
        'Mineral_Intake': 'Medium', 'Food_Patterns': 'Healthy', 'Fatigue': 0, 'Weakness': 0,
        'Bone_Pain': 0, 'Vision_Problems': 0, 'Gum_Bleeding': 0, 'Skin_Issues': 0,
        'Hemoglobin': 14.5, 'Calcium_Levels': 9.2, 'Vitamin_A': 45, 'Vitamin_B': 600,
        'Vitamin_C': 1.1, 'Vitamin_D': 40
    }
    
    df = pd.DataFrame([sample_data])
    prediction = model.predict(df)[0]
    print(f"Test Prediction (Random Forest): {'Open' if prediction == 1 else 'Closed'}")

if __name__ == "__main__":
    test_predictions()
