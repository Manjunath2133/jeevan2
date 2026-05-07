from django.shortcuts import render
from django.contrib.auth.decorators import login_required
import pandas as pd
import joblib
import os

# Load models and metrics
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def load_ml_resources():
    try:
        models = {
            'logistic_regression': joblib.load(os.path.join(MODELS_DIR, 'logistic_regression.joblib')),
            'random_forest': joblib.load(os.path.join(MODELS_DIR, 'random_forest.joblib')),
            'svm': joblib.load(os.path.join(MODELS_DIR, 'svm.joblib')),
            'knn': joblib.load(os.path.join(MODELS_DIR, 'knn.joblib'))
        }
        metrics = joblib.load(os.path.join(MODELS_DIR, 'metrics.joblib'))
        return models, metrics
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None

@login_required
def dashboard(request):
    _, metrics = load_ml_resources()
    best_algo = max(metrics, key=metrics.get) if metrics else "N/A"
    
    context = {
        'metrics': metrics,
        'best_algo': best_algo
    }
    return render(request, 'predictor/dashboard.html', context)

@login_required
def predict(request):
    if request.method == 'POST':
        # Collect all inputs
        data = {
            'AF3': float(request.POST.get('AF3')),
            'AF4': float(request.POST.get('AF4')),
            'F3': float(request.POST.get('F3')),
            'F4': float(request.POST.get('F4')),
            'F7': float(request.POST.get('F7')),
            'F8': float(request.POST.get('F8')),
            'FC5': float(request.POST.get('FC5')),
            'FC6': float(request.POST.get('FC6')),
            'T7': float(request.POST.get('T7')),
            'T8': float(request.POST.get('T8')),
            'P7': float(request.POST.get('P7')),
            'P8': float(request.POST.get('P8')),
            'O1': float(request.POST.get('O1')),
            'O2': float(request.POST.get('O2')),
            'Age': int(request.POST.get('Age')),
            'Gender': request.POST.get('Gender'),
            'Income_Level': request.POST.get('Income_Level'),
            'Diet_Type': request.POST.get('Diet_Type'),
            'Sunlight_Exposure': request.POST.get('Sunlight_Exposure'),
            'Physical_Activity': request.POST.get('Physical_Activity'),
            'Vitamin_Intake': request.POST.get('Vitamin_Intake'),
            'Mineral_Intake': request.POST.get('Mineral_Intake'),
            'Food_Patterns': request.POST.get('Food_Patterns'),
            'Fatigue': int(request.POST.get('Fatigue', 0)),
            'Weakness': int(request.POST.get('Weakness', 0)),
            'Bone_Pain': int(request.POST.get('Bone_Pain', 0)),
            'Vision_Problems': int(request.POST.get('Vision_Problems', 0)),
            'Gum_Bleeding': int(request.POST.get('Gum_Bleeding', 0)),
            'Skin_Issues': int(request.POST.get('Skin_Issues', 0)),
            'Hemoglobin': float(request.POST.get('Hemoglobin')),
            'Calcium_Levels': float(request.POST.get('Calcium_Levels')),
            'Vitamin_A': float(request.POST.get('Vitamin_A')),
            'Vitamin_B': float(request.POST.get('Vitamin_B')),
            'Vitamin_C': float(request.POST.get('Vitamin_C')),
            'Vitamin_D': float(request.POST.get('Vitamin_D')),
        }
        
        input_df = pd.DataFrame([data])
        
        models, metrics = load_ml_resources()
        predictions = {}
        
        predictions_list = []
        if models:
            for name, pipeline in models.items():
                pred = pipeline.predict(input_df)[0]
                predictions_list.append({
                    'name': name.replace('_', ' ').title(),
                    'pred': "Open" if pred == 1 else "Closed",
                    'id': name
                })
        
        context = {
            'predictions': predictions_list,
            'input_data': data,
            'metrics': metrics,
            'best_algo': max(metrics, key=metrics.get) if metrics else None,
            'top_prediction': next((p['pred'] for p in predictions_list if p['id'] == 'random_forest'), "N/A")
        }
        return render(request, 'predictor/results.html', context)
    
    return redirect('dashboard')
