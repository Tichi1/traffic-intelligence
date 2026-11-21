from database import get_connection
from sun_utils import is_daylight

conn = get_connection()
cur = conn.cursor()

# we are doing old collection here. 
# Get every row that doesn't have is_daylight yet
cur.execute("SELECT id, timestamp FROM camera_observations WHERE is_daylight IS NULL")
rows = cur.fetchall()
print(f"Rows to update: {len(rows)}")

day = 0
night = 0
for row_id, ts in rows:
    flag = is_daylight(ts)
    cur.execute("UPDATE camera_observations SET is_daylight = %s WHERE id = %s", (flag, row_id))
    if flag:
        day += 1
    else:
        night += 1

conn.commit()
cur.close()
conn.close()

print(f"✅ Done! Daylight rows: {day} | Night rows: {night}")