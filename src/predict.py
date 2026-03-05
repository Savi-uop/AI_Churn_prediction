import joblib
import pandas as pd


def load_model():
    model = joblib.load("models/churn_model.pkl")
    return model


def predict_churn(input_data: dict):

    model = load_model()

    # Convert input to DataFrame
    df = pd.DataFrame([input_data])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    result = {
        "churn_prediction": int(prediction),
        "churn_probability": float(probability)
    }

    return result


if __name__ == "__main__":

    sample_input = {
        "usage_frequency": 5,
        "subscription_type": "Free",
        "login_activity_days": 2,
        "support_tickets": 4,
        "payment_history_score": 55
    }

    result = predict_churn(sample_input)

    print("\nPrediction Result")
    print(result)