"""
File for creating/training the model and saving it
"""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from preprocessing import create_preprocessor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Load the titanic csv file
df = pd.read_csv(r".\data\raw\titanic.csv")

# Separate features and target
# Drop a few columns, that are not needed
X = df.drop(columns=["Survived", "PassengerId", "Name", "Cabin", "Ticket"])
y = df["Survived"]


# Split dataset for model evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Withouth any settings
# Accuracy: 0.8212
# ROC-AUC: 0.8893
# Combine preprocessing and model
model = Pipeline(
    [
        ("preprocessing", create_preprocessor(scale_numeric=True)),
        ("classifier", RandomForestClassifier(random_state=42)),
    ]
)

# Train model
model.fit(X_train, y_train)

# Save model
joblib.dump(model, r".\models\model.pkl")

print("Model saved successfully!")

# Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model accuracy: {accuracy:.4f}")

probabilities = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, probabilities)

print(f"ROC-AUC: {roc_auc:.4f}")

plt.figure(figsize=(10, 5))

plt.plot(y_test.values[:50], label="Actual", marker="o")
plt.plot(predictions[:50], label="Predicted", marker="x")

plt.xlabel("Passenger")
plt.ylabel("Survival (0/1)")
plt.title("Actual vs Predicted Survival")
plt.legend()

plt.show()
