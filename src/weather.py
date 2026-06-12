import requests

API_KEY = "d1ae378f3c330c9234fdff760208bc32"

def get_weather(lat, lon):
    url = (
        f"https://api.openweathermap.org/data/2.5/onecall?"
        f"lat={lat}&lon={lon}&exclude=minutely&units=metric&appid={API_KEY}"
    )

    response = requests.get(url)
    data = response.json()

    # Extract needed weather parameters
    current = data.get("current", {})
    daily = data.get("daily", [{}])[0]

    weather_info = {
        "temp": current.get("temp"),
        "humidity": current.get("humidity"),
        "wind": current.get("wind_speed"),
        "rain": daily.get("rain", 0),
        "uvi": current.get("uvi"),
        "summary": daily.get("summary", "No description available")
    }

    return weather_info
