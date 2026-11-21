import pandas as pd
import matplotlib.pyplot as plt
import psycopg2
from config import DB_CONFIG


# Connect and load data
conn = psycopg2.connect(**DB_CONFIG)
df = pd.read_sql("""
    SELECT camera_location, vehicle_count, timestamp, 
           hour, day_of_week, is_weekend, temperature, weather_condition
    FROM camera_observations 
    WHERE temperature IS NOT NULL AND vehicle_count >= 0
    ORDER BY timestamp
""", conn)
conn.close()

# print summary statistics
print(f"Total observations: {len(df)}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"\nAverage vehicles by camera:")
print(df.groupby('camera_location')['vehicle_count'].mean().sort_values(ascending=False).round(2))
print(f"\nAverage vehicles by hour:")
print(df.groupby('hour')['vehicle_count'].mean().sort_values(ascending=False).round(2))
print(f"\nWeekday vs Weekend:")
print(df.groupby('is_weekend')['vehicle_count'].mean().round(2))


# Plot 1 :Average vehicles by camera
plt.figure(figsize=(12,5))
df.groupby('camera_location')['vehicle_count'].mean().sort_values().plot(kind='barh', color='steelblue')
plt.title('Average Vehicle Count by Camera Location')
plt.xlabel('Average Vehicles per Frame')
plt.tight_layout()
plt.savefig('chart_by_camera.png')
print("\n✅ Saved chart_by_camera.png")

# Plot 2 :Traffic by hour of day
plt.figure(figsize=(10,5))
df.groupby('hour')['vehicle_count'].mean().plot(kind='line', marker='o', color='steelblue')
plt.title('Average Vehicle Count by Hour of Day')
plt.xlabel('Hour')
plt.ylabel('Average Vehicles')
plt.xticks(range(0,24))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('chart_by_hour.png')
print("✅ Saved chart_by_hour.png")

# Plot 3 — Sandy Point specifically
plt.figure(figsize=(10,5))
sandy = df[df['camera_location'] == 'US 50 AT SANDY POINT EAST']
sandy.groupby('hour')['vehicle_count'].mean().plot(kind='line', marker='o', color='orange')
plt.title('Sandy Point East — Average Traffic by Hour')
plt.xlabel('Hour')
plt.ylabel('Average Vehicles')
plt.xticks(range(0,24))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('chart_sandy_point.png')
print("✅ Saved chart_sandy_point.png")

print("\nDone!")