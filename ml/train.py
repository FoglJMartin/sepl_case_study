"""
File for creating/training the model and saving it
"""
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from preprocessing import create_preprocessor


#Load the titanic csv file
df = pd.read_csv(r".\data\raw\titanic.csv")

#Separate features and target
X = df.drop(columns=["Survived", "PassengerId", "Name", "Cabin", "Ticket"])
y = df["Survived"]


#Split dataset for model evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


#Combine preprocessing and model
model = Pipeline([
    ("preprocessing", create_preprocessor(True)),
    ("classifier", RandomForestClassifier(random_state=42))
])


#Train model
model.fit(X_train, y_train)


#Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model accuracy: {accuracy:.4f}")


#Save model
joblib.dump(model, r".\models\model.pkl")

print("Model saved successfully!")