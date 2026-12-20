"""Listings per neighbourhood + share of entire homes on an interactive map."""
import folium
import pandas as pd

df = pd.read_csv("listings.csv.gz", usecols=["neighbourhood_cleansed", "room_type", "latitude", "longitude"])
stats = df.groupby("neighbourhood_cleansed").agg(
    listings=("room_type", "size"),
    entire_home_share=("room_type", lambda s: (s == "Entire home/apt").mean()),
).reset_index()
print(stats.sort_values("listings", ascending=False).head(10).round(2).to_string(index=False))

m = folium.Map(location=[df.latitude.mean(), df.longitude.mean()], zoom_start=11)
folium.Choropleth(
    geo_data="neighbourhoods.geojson", data=stats, columns=["neighbourhood_cleansed", "listings"],
    key_on="feature.properties.neighbourhood", fill_color="YlOrRd", fill_opacity=0.7, line_opacity=0.3,
    legend_name="Listings per neighbourhood",
).add_to(m)
m.save("rental_map.html")
print("open rental_map.html")
