# 3 projects on real Airbnb data 🏠

**Data:** [insideairbnb.com](https://insideairbnb.com/get-the-data/) → pick a city → download
`listings.csv.gz` (detailed listings), `reviews.csv.gz` (detailed reviews) and `neighbourhoods.geojson`.
Put them in this folder (no need to unzip). Files are refreshed every few months — copy the current links from the site.

## 1. Price model that explains itself — `price_model.py`
Gradient boosting on size, location, room type and reviews; SHAP shows *why* each listing costs what it costs.
**Take it further:** a Streamlit "what should I charge?" form for hosts.

## 2. What guests actually care about — `reviews.py`
Sentiment of every review (VADER) joined with listing amenities → which amenities go with happier guests.
**Take it further:** swap VADER for a transformer model and compare.

## 3. Short-term rental map — `rental_map.py`
Listings per neighbourhood and the share of entire homes, on an interactive map.
**Take it further:** compare two snapshots of the same city a year apart.
