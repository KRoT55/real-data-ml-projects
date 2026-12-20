"""Review sentiment x amenities: which amenities go with happier guests."""
import json
import nltk
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()

reviews = pd.read_csv("reviews.csv.gz", usecols=["listing_id", "comments"]).dropna()
reviews = reviews.sample(min(50_000, len(reviews)), random_state=0)  # VADER is English-only and slow-ish
reviews["sentiment"] = reviews["comments"].astype(str).map(lambda t: sia.polarity_scores(t)["compound"])
per_listing = reviews.groupby("listing_id")["sentiment"].mean()

listings = pd.read_csv("listings.csv.gz", usecols=["id", "amenities"]).set_index("id")
listings["amenities"] = listings["amenities"].map(lambda s: set(json.loads(s)) if isinstance(s, str) else set())
df = listings.join(per_listing, how="inner")

rows = []
for amenity in pd.Series([a for s in df["amenities"] for a in s]).value_counts().index[:80]:
    has = df["amenities"].map(lambda s: amenity in s)
    if 50 <= has.sum() <= len(df) - 50:
        rows.append({"amenity": amenity, "with": df.loc[has, "sentiment"].mean(),
                     "without": df.loc[~has, "sentiment"].mean(), "n": int(has.sum())})
res = pd.DataFrame(rows)
res["lift"] = res["with"] - res["without"]
print(res.sort_values("lift", ascending=False).round(3).head(15).to_string(index=False))
print("\nCorrelation, not causation: bigger/pricier places have more amenities AND happier guests.")
