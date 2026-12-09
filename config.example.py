"""Copy this to config.py and fill in real values. config.py is gitignored."""

WEATHER_API_KEY = "your_openweathermap_key"

WEATHER_ZONES = {
    "DC Side": {"lat": 38.93, "lon": -76.90},
    "Bay Bridge": {"lat": 38.98, "lon": -76.38},
    "Eastern Shore": {"lat": 38.85, "lon": -76.08},
}

DB_CONFIG = {
    "host": "localhost",
    "database": "traffic_intelligence",
    "user": "postgres",
    "password": "your_password_here",
}
