import pandas as pd
import glob
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Detect all 'sero_features' CSV files
path = os.getcwd()
all_files = glob.glob(os.path.join(path, "sero_features_*.csv"))

if not all_files:
    print("Error: No CSV files found! Make sure sero_features_XX.csv files are in this folder.")
    exit()

print(f"Found {len(all_files)} files. Merging for training...")

# 2. Merge and Clean Data
df_list = [pd.read_csv(f) for f in all_files]
final_df = pd.concat(df_list, axis=0, ignore_index=True).dropna()

X = final_df.drop('Target', axis=1)
y = final_df['Target']

# 3. Scaling and Model Building
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 'balanced' weights help in detecting Risky (2,3,4) behavior accurately
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_scaled, y)

# 4. Save Final Files
joblib.dump(model, 'driver_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("--- Training Success! ---")
print("Classes identified:", final_df['Target'].unique())