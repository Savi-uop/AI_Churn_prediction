import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from data_processing import preprocess_data

X_train, X_test, y_train, y_test, preprocessor = preprocess_data("data/churn_dataset.csv")

models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

best_model = None
best_score = 0

for name, model in models.items():

    pipe = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", model)
    ])

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)

    print(f"\n{name}")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    score = pipe.score(X_test, y_test)

    if score > best_score:
        best_score = score
        best_model = pipe

joblib.dump(best_model, "models/churn_model.pkl")

print("Best model saved.")