import requests
import json
import time

def test_api():
    url = "http://localhost:8000/predict"
    payload = {
      "customer_id": 12345,
      "product_id": 1360,
      "region": "South Asia",
      "market": "Pacific Asia",
      "sales": 327.75,
      "quantity": 1,
      "shipping_mode": "Standard Class",
      "scheduled_days": 4,
      "order_month": 1,
      "order_dayofweek": 2,
      "is_weekend": False,
      "is_festival_period": False,
      "is_monsoon_season": False,
      "historical_delays": [0, 1, 0, 0, 2]
    }
    
    print(f"Testing API at {url}...")
    try:
        response = requests.post(url, json=payload, timeout=10)
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            print("Response:", json.dumps(response.json(), indent=2))
            return True
        else:
            print("Error:", response.text)
            return False
    except Exception as e:
        print(f"Connection failed: {e}")
        return False

if __name__ == "__main__":
    # Wait for API reload
    print("Waiting for API reload...")
    time.sleep(5)
    
    success = test_api()
    if not success:
        print("Retrying in 5s...")
        time.sleep(5)
        success = test_api()
    
    if success:
        print("API Verification SUCCESS")
    else:
        print("API Verification FAILED")
