# 1. Create the environment (named 'venv')

python -m venv venv

# 2. Activate it

# You should see (venv) appear in your terminal prompt

.\venv\Scripts\activate

# 3. Now install your stuff safely

pip install pandas

# Step 1

===============

import json
import pandas as pd

with open("raw/dataset.json") as f:
data = json.load(f) # ✅ load whole JSON at once

df = pd.DataFrame(data)

print(df.head())
print(df.columns)
print("Total samples:", len(df))

print(df["target"].value_counts())

# Output

===================

# Columns

project
commit_id
target ✅ (label)
func ✅ (code)

# Dataset size

Total samples: 27,318

# Label distribution

0 (non-vulnerable): 14,858
1 (vulnerable): 12,460

# Step 2

===============

1. Remove duplicates
2. Remove empty code
3. Reset index

import json
import pandas as pd

# Load data

with open("raw/dataset.json") as f:
data = json.load(f)

df = pd.DataFrame(data)

print("Before cleaning:", len(df))

# 1. Remove duplicates (based on code)

df = df.drop_duplicates(subset=["func"])

# 2. Remove empty/null code

df = df[df["func"].notnull()]
df = df[df["func"].str.strip() != ""]

# 3. Reset index

df = df.reset_index(drop=True)

print("After cleaning:", len(df))

# Check label distribution again

print(df["target"].value_counts())

# Output

==========

Before cleaning: 27318
After cleaning: 27258
target
0 14833
1 12425
Name: count, dtype: int64
(venv) PS E:\thesis\train>

# Step 3 - ML experiment setup Data Splitting

===============

# Train set → model learns

# Validation set → tune model

# Test set → final evaluation (VERY IMPORTANT)

# install

pip install scikit-learn

# Code Start

import json
import pandas as pd
from sklearn.model_selection import train_test_split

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

# Output

print("Train size:", len(X_train))
print("Validation size:", len(X_val))
print("Test size:", len(X_test))

print("\nTrain distribution:\n", y_train.value_counts())
print("\nValidation distribution:\n", y_val.value_counts())
print("\nTest distribution:\n", y_test.value_counts())

# Code End

# Output

python test_dataset.py
Train size: 19080
Train size: 19080
Validation size: 4089
Test size: 4089

Train distribution:
target
0 10383
1 8697
Name: count, dtype: int64

Validation distribution:
target
0 2225
1 1864
Name: count, dtype: int64

Test distribution:
target
0 2225
1 1864
Name: count, dtype: int64
(venv) PS E:\thesis\train>

# Step 4 - Train BaseLine Model

# start Code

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

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_vec, y_train)

# Predict

y_pred = model.predict(X_val_vec)

# Evaluate

print("\nValidation Results:\n")
print(classification_report(y_val, y_pred))

# end Code

# output

Class 0 (safe):
precision = 0.61
recall = 0.69
f1-score = 0.65

Class 1 (vulnerable):
precision = 0.56
recall = 0.47
f1-score = 0.51

Accuracy = 0.59

# improvement the model

model = RandomForestClassifier(
n_estimators=200,
class_weight="balanced",
random_state=42
)
