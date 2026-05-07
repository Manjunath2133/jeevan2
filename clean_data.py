import pandas as pd
import numpy as np

# Load the enhanced dataset
df = pd.read_csv('enhanced_eeg_data.csv')
initial_len = len(df)
print(f"Initial rows: {initial_len}")

# List of EEG columns
eeg_cols = ['AF3','AF4','F3','F4','F7','F8','FC5','FC6','T7','T8','P7','P8','O1','O2']

# Remove outliers using the 1st and 99th percentiles
for col in eeg_cols:
    q_low = df[col].quantile(0.01)
    q_hi = df[col].quantile(0.99)
    df = df[(df[col] < q_hi) & (df[col] > q_low)]

final_len = len(df)
print(f"Rows after cleaning: {final_len}")
print(f"Removed {initial_len - final_len} outlier rows (artifacts).")

# Save the cleaned dataset
df.to_csv('cleaned_eeg_data.csv', index=False)
