#!/usr/bin/env python
# coding: utf-8

# In[4]:


import sys
import os
from pathlib import Path

PROJECT_PATH = Path(r"C:\Users\aritr\Documents\Codex\2026-06-07\files-mentioned-by-the-user-amdox")

os.chdir(PROJECT_PATH)
sys.path.insert(0, str(PROJECT_PATH / "src"))

print("Current folder:", os.getcwd())
print("Source folder exists:", (PROJECT_PATH / "src" / "neuralretail").exists())

from neuralretail.pipeline import build_demo_artifacts

artifacts = build_demo_artifacts()

print("Project loaded successfully")


# In[5]:


import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# In[6]:


artifacts.transactions.head()


# In[7]:


artifacts.customers.head()


# In[8]:


artifacts.products.head()


# In[9]:


artifacts.inventory.head()


# In[10]:


print("Total transactions:", len(artifacts.transactions))
print("Total customers:", len(artifacts.customers))
print("Total products:", len(artifacts.products))
print("Inventory rows:", len(artifacts.inventory))
print("Forecast rows:", len(artifacts.forecast))
print("Customer score rows:", len(artifacts.customer_scores))


# In[11]:


artifacts.kpis


# In[12]:


daily = artifacts.transactions.copy()
daily["date"] = pd.to_datetime(daily["date"])

daily_revenue = daily.groupby("date", as_index=False)["revenue"].sum()
daily_revenue.head()


# In[13]:


px.line(
    daily_revenue,
    x="date",
    y="revenue",
    title="Daily Revenue Trend"
)


# In[14]:


category_revenue = artifacts.transactions.groupby(
    "category", as_index=False
)["revenue"].sum()

category_revenue


# In[15]:


px.bar(
    category_revenue,
    x="category",
    y="revenue",
    title="Revenue by Product Category"
)


# In[16]:


artifacts.forecast.head()


# In[17]:


sku_id = "SKU-0001"

sku_forecast = artifacts.forecast[
    artifacts.forecast["sku"] == sku_id
]

sku_forecast.head()


# In[18]:


px.line(
    sku_forecast,
    x="date",
    y="forecast_quantity",
    title=f"30-Day Demand Forecast for {sku_id}"
)


# In[19]:


fig = go.Figure()

fig.add_trace(go.Scatter(
    x=sku_forecast["date"],
    y=sku_forecast["upper_90"],
    mode="lines",
    name="Upper 90%",
    line=dict(width=0)
))

fig.add_trace(go.Scatter(
    x=sku_forecast["date"],
    y=sku_forecast["lower_90"],
    mode="lines",
    name="Lower 90%",
    fill="tonexty",
    line=dict(width=0)
))

fig.add_trace(go.Scatter(
    x=sku_forecast["date"],
    y=sku_forecast["forecast_quantity"],
    mode="lines+markers",
    name="Forecast Quantity"
))

fig.update_layout(
    title=f"Demand Forecast with 90% Prediction Interval for {sku_id}",
    xaxis_title="Date",
    yaxis_title="Quantity"
)

fig.show()


# In[20]:


forecast_leaderboard = artifacts.forecast.groupby(
    ["sku", "category"], as_index=False
)["forecast_quantity"].sum().sort_values(
    "forecast_quantity", ascending=False
)

forecast_leaderboard.head(20)


# In[21]:


segment_summary = artifacts.customer_scores.groupby(
    "segment", as_index=False
).agg(
    customers=("customer_id", "count"),
    avg_churn=("churn_probability", "mean"),
    total_revenue=("monetary", "sum")
)

segment_summary


# In[22]:


px.bar(
    segment_summary,
    x="segment",
    y="customers",
    color="avg_churn",
    title="Customer Segments and Average Churn Risk"
)


# In[23]:


artifacts.customer_scores[
    [
        "customer_id",
        "region",
        "loyalty_tier",
        "segment",
        "churn_probability",
        "risk_decile",
        "retention_action"
    ]
].head(20)


# In[24]:


high_risk_customers = artifacts.customer_scores[
    artifacts.customer_scores["churn_probability"] >= 0.70
]

high_risk_customers[
    [
        "customer_id",
        "segment",
        "churn_probability",
        "risk_decile",
        "retention_action"
    ]
].head(20)


# In[25]:


heatmap = artifacts.customer_scores.pivot_table(
    index="segment",
    columns="risk_decile",
    values="customer_id",
    aggfunc="count",
    fill_value=0
)

heatmap


# In[26]:


px.imshow(
    heatmap,
    title="Churn Risk Heatmap: Segment vs Risk Decile"
)


# In[27]:


artifacts.inventory_health[
    [
        "sku",
        "supplier",
        "on_hand",
        "reorder_point",
        "safety_stock",
        "eoq",
        "recommended_order_qty",
        "stockout_risk",
        "dead_stock_risk",
        "urgency"
    ]
].head(20)


# In[28]:


critical_inventory = artifacts.inventory_health[
    artifacts.inventory_health["urgency"] == "Critical"
]

critical_inventory[
    [
        "sku",
        "supplier",
        "on_hand",
        "reorder_point",
        "recommended_order_qty",
        "stockout_risk"
    ]
].head(20)


# In[29]:


px.scatter(
    artifacts.inventory_health,
    x="stockout_risk",
    y="dead_stock_risk",
    color="urgency",
    size="forecast_30d",
    hover_name="sku",
    title="Inventory Stockout and Dead Stock Risk"
)


# In[30]:


artifacts.elasticity


# In[31]:


px.bar(
    artifacts.elasticity,
    x="category",
    y="elasticity",
    color="r2",
    title="Price Elasticity by Category"
)


# In[32]:


artifacts.metrics


# In[33]:


top_segment = segment_summary.sort_values("total_revenue", ascending=False).iloc[0]
top_forecast_sku = forecast_leaderboard.iloc[0]
critical_count = len(critical_inventory)

print("Final Business Insights")
print("-----------------------")
print(f"Highest revenue customer segment: {top_segment['segment']}")
print(f"Top forecasted demand SKU: {top_forecast_sku['sku']}")
print(f"Critical inventory items: {critical_count}")
print(f"Forecast MAPE proxy: {artifacts.metrics['forecast_mape_proxy']:.2%}")
print(f"Churn AUC proxy: {artifacts.metrics['churn_auc_proxy']:.2f}")


# In[34]:


artifacts.transactions.to_csv("transactions.csv", index=False)
artifacts.customers.to_csv("customers.csv", index=False)
artifacts.products.to_csv("products.csv", index=False)
artifacts.inventory.to_csv("inventory.csv", index=False)
artifacts.forecast.to_csv("demand_forecast.csv", index=False)
artifacts.customer_scores.to_csv("customer_churn_scores.csv", index=False)
artifacts.inventory_health.to_csv("inventory_recommendations.csv", index=False)
artifacts.elasticity.to_csv("price_elasticity.csv", index=False)

print("All CSV files exported successfully")


# In[ ]:




