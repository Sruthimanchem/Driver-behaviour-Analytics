import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# 1. Load the dataset
print("Loading data...")
df = pd.read_csv('features_14.csv')

# 2. Separate Features (X) and Target (y)
# 'Target' is our label (1=Normal, 2,3,4=Different Aggressive Behaviors)
X = df.drop('Target', axis=1)
y = df['Target']

# 3. Split the data (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Feature Scaling (Crucial for sensor data consistency)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Initialize and Train the Model
print("Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 6. Evaluate the Model
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Visualize Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['C1', 'C2', 'C3', 'C4'], 
            yticklabels=['C1', 'C2', 'C3', 'C4'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Driver Behavior Confusion Matrix')
plt.savefig('confusion_matrix.png')
print("Confusion Matrix saved as 'confusion_matrix.png'")

# 8. Save the Model and Scaler for Real-Time Use
joblib.dump(model, 'driver_behavior_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel and Scaler saved successfully!")

# 9. Feature Importance (Which sensor data matters most?)
importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
print("\nTop 5 Most Important Features:")
print(feature_importance_df.sort_values(by='Importance', ascending=False).head(5))