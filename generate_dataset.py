import pandas as pd
import numpy as np

np.random.seed(42)

n = 6000

data = pd.DataFrame({
    "usage_frequency": np.random.poisson(20, n),
    "subscription_type": np.random.choice(["Free", "Basic", "Pro"], n, p=[0.4, 0.35, 0.25]),
    "login_activity_days": np.random.randint(1, 30, n),
    "support_tickets": np.random.poisson(2, n),
    "payment_history_score": np.random.randint(50, 100, n),
})

# Introduce churn logic
data["churn"] = (
    (data["usage_frequency"] < 10) &
    (data["login_activity_days"] < 5) |
    (data["payment_history_score"] < 60)
).astype(int)

# Add missing values
for col in ["usage_frequency", "subscription_type"]:
    data.loc[data.sample(frac=0.05).index, col] = np.nan

data.to_csv("data/churn_dataset.csv", index=False)

print("Dataset created.")