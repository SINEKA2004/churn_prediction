import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import pickle

data = {
    "tenure": [1,2,3,10,12,24,30,36,40,50],
    "monthly_charges": [80,75,90,60,65,50,55,45,40,30],
    "support_calls": [5,4,4,2,1,1,0,0,0,0],
    "contract_type": ["month","month","month","year","year","year","year","year","year","year"],
    "churn": [1,1,1,1,0,0,0,0,0,0]
}

df = pd.DataFrame(data)

encoder = LabelEncoder()
df["contract_type"] = encoder.fit_transform(df["contract_type"])

X = df.drop("churn", axis=1)
y = df["churn"]

model = LogisticRegression()
model.fit(X, y)

pickle.dump(model, open("churn_model.pkl", "wb"))
print("Model saved!")
