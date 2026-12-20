"""Explainable Airbnb price model: gradient boosting + SHAP."""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

df = pd.read_csv("listings.csv.gz")
df["price"] = df["price"].astype(str).str.replace(r"[$,]", "", regex=True).astype(float)
df = df[df["price"].between(10, df["price"].quantile(0.99))]

num = ["accommodates", "bedrooms", "beds", "bathrooms", "latitude", "longitude", "minimum_nights",
       "number_of_reviews", "review_scores_rating", "availability_365"]
cat = ["room_type", "neighbourhood_cleansed"]
num = [c for c in num if c in df.columns]
X = pd.get_dummies(df[num + cat], columns=cat, dtype=float)
y = np.log(df["price"])  # prices are skewed: model the log

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
print(f"MAE: {mean_absolute_error(np.exp(yte), np.exp(model.predict(Xte))):.1f} per night")

sample = Xte.sample(min(500, len(Xte)), random_state=0)
explainer = shap.TreeExplainer(model)  # fast, exact for tree models
sv = explainer(sample)
shap.plots.beeswarm(sv, max_display=15, show=False)
__import__("matplotlib.pyplot").pyplot.savefig("shap_summary.png", bbox_inches="tight", dpi=150)
print("saved shap_summary.png")
