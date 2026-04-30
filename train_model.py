"""
train_model.py
--------------
Trains a simple RandomForest classifier on the Iris dataset and
saves it to disk as 'model.pkl' using joblib.

In a real project the model would be trained on your actual data.
Here we use Iris as a stand-in so the pipeline has something to load.

Run once:
    python train_model.py
"""

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

MODEL_PATH = "model.pkl"

def train_and_save() -> None:
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"[TRAIN] Test accuracy: {acc:.4f}")

    joblib.dump(clf, MODEL_PATH)
    print(f"[TRAIN] Model saved → {MODEL_PATH}")

if __name__ == "__main__":
    train_and_save()