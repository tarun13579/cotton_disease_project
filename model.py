import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("cotton_plant_dataset.csv")

# Encode categorical columns
le = LabelEncoder()

for col in df.columns:
    df[col] = le.fit_transform(df[col])

# Features & target
X = df.drop("Disease_Type", axis=1)
y = df["Disease_Type"]

# Train Model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# Save Model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")
