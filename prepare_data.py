import pandas as pd
import numpy as np

# Load the original EEG data
eeg_df = pd.read_csv('EEG-Eye-State.csv')
num_rows = len(eeg_df)

# Seed for reproducibility
np.random.seed(42)

# 1. Demographic & Lifestyle
eeg_df['Age'] = np.random.randint(18, 80, size=num_rows)
eeg_df['Gender'] = np.random.choice(['Male', 'Female', 'Other'], size=num_rows)
eeg_df['Income_Level'] = np.random.choice(['Low', 'Medium', 'High'], size=num_rows)
eeg_df['Diet_Type'] = np.random.choice(['Vegetarian', 'Non-Vegetarian', 'Vegan'], size=num_rows)
eeg_df['Sunlight_Exposure'] = np.random.choice(['Low', 'Medium', 'High'], size=num_rows)
eeg_df['Physical_Activity'] = np.random.choice(['Low', 'Medium', 'High'], size=num_rows)

# 2. Dietary Intake
eeg_df['Vitamin_Intake'] = np.random.choice(['Low', 'Medium', 'High'], size=num_rows)
eeg_df['Mineral_Intake'] = np.random.choice(['Low', 'Medium', 'High'], size=num_rows)
eeg_df['Food_Patterns'] = np.random.choice(['Regular', 'Irregular', 'Healthy', 'Junk-Heavy'], size=num_rows)

# 3. Clinical Symptoms (Binary: 0=No, 1=Yes)
eeg_df['Fatigue'] = np.random.choice([0, 1], size=num_rows)
eeg_df['Weakness'] = np.random.choice([0, 1], size=num_rows)
eeg_df['Bone_Pain'] = np.random.choice([0, 1], size=num_rows)
eeg_df['Vision_Problems'] = np.random.choice([0, 1], size=num_rows)
eeg_df['Gum_Bleeding'] = np.random.choice([0, 1], size=num_rows)
eeg_df['Skin_Issues'] = np.random.choice([0, 1], size=num_rows)

# 4. Laboratory Values (Continuous)
eeg_df['Hemoglobin'] = np.random.uniform(10, 18, size=num_rows)
eeg_df['Calcium_Levels'] = np.random.uniform(8.5, 10.5, size=num_rows)
eeg_df['Vitamin_A'] = np.random.uniform(20, 60, size=num_rows)
eeg_df['Vitamin_B'] = np.random.uniform(200, 900, size=num_rows)
eeg_df['Vitamin_C'] = np.random.uniform(0.4, 2.0, size=num_rows)
eeg_df['Vitamin_D'] = np.random.uniform(20, 100, size=num_rows)

# Save the enhanced dataset
eeg_df.to_csv('enhanced_eeg_data.csv', index=False)
print(f"Enhanced dataset created with {num_rows} rows and {len(eeg_df.columns)} columns.")
print("Columns:", list(eeg_df.columns))
