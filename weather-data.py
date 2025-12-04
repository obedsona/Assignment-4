import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset (replace with your CSV file path)
df = pd.read_csv("weather_data.csv")

# Inspect structure
print(df.head())
print(df.info())
print(df.describe())

# Handle missing values
df = df.dropna(subset=["Temperature", "Rainfall", "Humidity"])  # or use fillna()

# Convert date column to datetime
df["Date"] = pd.to_datetime(df["Date"])

# Filter relevant columns
df = df[["Date", "Temperature", "Rainfall", "Humidity"]]

# Daily stats
daily_mean = np.mean(df["Temperature"])
daily_std = np.std(df["Temperature"])

# Monthly stats
df["Month"] = df["Date"].dt.month
monthly_stats = df.groupby("Month").agg({
    "Temperature": ["mean", "min", "max", "std"],
    "Rainfall": "sum",
    "Humidity": "mean"
})
print(monthly_stats)

# Line chart – daily temperature
plt.figure(figsize=(10,5))
plt.plot(df["Date"], df["Temperature"], label="Daily Temp")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.title("Daily Temperature Trends")
plt.legend()
plt.savefig("daily_temperature.png")
plt.close()

# Bar chart – monthly rainfall
monthly_rainfall = df.groupby("Month")["Rainfall"].sum()
monthly_rainfall.plot(kind="bar", figsize=(8,5), color="skyblue")
plt.title("Monthly Rainfall Totals")
plt.xlabel("Month")
plt.ylabel("Rainfall (mm)")
plt.savefig("monthly_rainfall.png")
plt.close()

# Scatter plot – humidity vs temperature
plt.scatter(df["Temperature"], df["Humidity"], alpha=0.5)
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.title("Humidity vs Temperature")
plt.savefig("humidity_vs_temperature.png")
plt.close()

# Combined plots
fig, axs = plt.subplots(2, 1, figsize=(10,8))
axs[0].plot(df["Date"], df["Temperature"], color="red")
axs[0].set_title("Temperature Trend")
axs[1].bar(monthly_rainfall.index, monthly_rainfall.values, color="blue")
axs[1].set_title("Monthly Rainfall")
plt.tight_layout()
plt.savefig("combined_plots.png")
plt.close()

# Group by season (example: DJF, MAM, JJA, SON)
df["Season"] = df["Month"].map({
    12:"Winter", 1:"Winter", 2:"Winter",
    3:"Spring", 4:"Spring", 5:"Spring",
    6:"Summer", 7:"Summer", 8:"Summer",
    9:"Autumn", 10:"Autumn", 11:"Autumn"
})

seasonal_stats = df.groupby("Season").agg({
    "Temperature": "mean",
    "Rainfall": "sum",
    "Humidity": "mean"
})
print(seasonal_stats)

# Export cleaned data
df.to_csv("cleaned_weather_data.csv", index=False)

# Write summary report
with open("summary_report.md", "w") as f:
    f.write("# Weather Data Insights\n\n")
    f.write("## Temperature Trends\n")
    f.write(f"- Average daily temperature: {daily_mean:.2f} °C\n")
    f.write("## Rainfall\n")
    f.write(f"- Total rainfall by month:\n{monthly_rainfall.to_string()}\n")
    f.write("## Humidity\n")
    f.write("- Humidity shows correlation with temperature (see scatter plot).\n")
