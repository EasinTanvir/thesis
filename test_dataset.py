import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Load data
with open("raw/dataset.json") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# Cleaning
df = df.drop_duplicates(subset=["func"])
df = df[df["func"].notnull()]
df = df[df["func"].str.strip() != ""]
df = df.reset_index(drop=True)

# Features and labels
X = df["func"]
y = df["target"]

# Split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# Convert code to numbers
vectorizer = TfidfVectorizer(max_features=5000)

X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

# Train model
# model = RandomForestClassifier(n_estimators=100, random_state=42)
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_vec, y_train)

# Predict
y_pred = model.predict(X_val_vec)

# Evaluate
print("\nValidation Results:\n")
print(classification_report(y_val, y_pred))