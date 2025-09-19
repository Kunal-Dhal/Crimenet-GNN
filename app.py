import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import folium
from streamlit_folium import st_folium
from geopy.distance import geodesic

# ===============================
# Load Data
# ===============================
ncrb_data = pd.read_csv("ncrb_data.csv")
district_info = pd.read_csv("district_info.csv")
population_data = pd.read_csv("population.csv")
district_coordinates = pd.read_csv("district_coordinates.csv")

# Merge datasets
merged_data = pd.merge(ncrb_data, district_info, on="district_id", how="left")
merged_data = pd.merge(merged_data, population_data, on=["district_id", "year"], how="left")

# ===============================
# Streamlit UI
# ===============================
st.title("🚨 CrimeNet - Crime Analysis with GNN")

selected_crime = st.selectbox("Select Crime Category", merged_data["crime_category"].unique())

st.subheader(f"📍 Crime Severity Map for {selected_crime} in 2022")

crime_counts = merged_data[merged_data["crime_category"] == selected_crime][["district", "crime_count"]]
crime_counts = crime_counts.merge(district_coordinates, on="district", how="left")

# Map
m = folium.Map(location=[20.9517, 85.0985], zoom_start=7)

crime_min, crime_max = crime_counts["crime_count"].min(), crime_counts["crime_count"].max()

def get_color(value):
    if crime_max == crime_min:
        return "#ffeda0"
    ratio = (value - crime_min) / (crime_max - crime_min)
    red = int(255 * ratio)
    green = int(255 * (1 - ratio))
    return f"#{red:02x}{green:02x}00"

# Plot all points
for _, row in crime_counts.iterrows():
    folium.CircleMarker(
        location=[row["lat"], row["lng"]],
        radius=8,
        popup=f"{row['district']}: {row['crime_count']}",
        color=get_color(row["crime_count"]),
        fill=True,
        fill_color=get_color(row["crime_count"])
    ).add_to(m)

# ===============================
# High + Low Risk Clusters
# ===============================
def get_cluster_center(df, district_name, k=3):
    """Return cluster center lat/lng from nearest neighbors."""
    target = df[df["district"] == district_name].iloc[0]
    target_coord = (target["lat"], target["lng"])
    df["dist"] = df.apply(lambda r: geodesic((r["lat"], r["lng"]), target_coord).km, axis=1)
    neighbors = df.sort_values("dist").head(k+1)  # includes itself
    center_lat = neighbors["lat"].mean()
    center_lng = neighbors["lng"].mean()
    max_radius_km = neighbors["dist"].max()
    return (center_lat, center_lng, max_radius_km)

# User option
highlight_option = st.radio("Highlight Clusters", ["None", "Top 3 Highest Risk", "Top 3 Lowest Risk"], horizontal=True)

if highlight_option == "Top 3 Highest Risk":
    top_high = crime_counts.nlargest(3, "crime_count")
    for _, row in top_high.iterrows():
        lat, lng, radius_km = get_cluster_center(crime_counts.copy(), row["district"], 3)
        folium.Circle(
            location=[lat, lng],
            radius=radius_km * 1000,
            color="red", weight=2, fill=True, fill_opacity=0.15,
            popup=f"🔥 High Risk Cluster: {row['district']}"
        ).add_to(m)

elif highlight_option == "Top 3 Lowest Risk":
    top_low = crime_counts.nsmallest(3, "crime_count")
    for _, row in top_low.iterrows():
        lat, lng, radius_km = get_cluster_center(crime_counts.copy(), row["district"], 3)
        folium.Circle(
            location=[lat, lng],
            radius=radius_km * 1000,
            color="blue", weight=2, fill=True, fill_opacity=0.15,
            popup=f"🟢 Low Risk Cluster: {row['district']}"
        ).add_to(m)

# Show map
st_folium(m, width=900, height=600)

# ===============================
# Table Below
# ===============================
st.subheader(f"📊 Crime Details for {selected_crime}")

sort_order = st.radio("Sort Order", ["Highest to Lowest", "Lowest to Highest"], horizontal=True)

crime_table = crime_counts.sort_values(by="crime_count", ascending=(sort_order == "Lowest to Highest"))
crime_table = crime_table[["district", "crime_count"]]  # remove lat/lng
crime_table = crime_table.rename(columns={"crime_count": "Crime Count in 2022"})

st.dataframe(crime_table.reset_index(drop=True), use_container_width=True, height=600)
