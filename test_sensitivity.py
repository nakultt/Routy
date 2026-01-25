import requests
import json
import random

def get_prediction(scenario_name, payload):
    url = "http://localhost:8000/predict"
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            data = response.json()
            print(f"\nScenario: {scenario_name}")
            print(f"  Input:  Region={payload.get('region')}, Season={payload.get('is_monsoon_season')}, Qty={payload.get('quantity')}")
            print(f"  Result: Prob={data['disruption_probability']:.4f}, Risk={data['risk_level']}")
            return data['disruption_probability']
        else:
            print(f"Error {response.status_code}: {response.text}")
            return None
    except Exception as e:
        print(f"Connection failed: {e}")
        return None

if __name__ == "__main__":
    # Scenario 1: Low Risk (US, No Weekend, Low Qty)
    low_risk = {
      "customer_id": 1,
      "product_id": 1,
      "region": "US Center",
      "market": "USCA",
      "sales": 100.0,
      "quantity": 1,
      "shipping_mode": "Standard Class",
      "scheduled_days": 4,
            "order_month": 4,
      "is_weekend": False,
      "is_festival_period": False,
      "is_monsoon_season": False,
      "historical_delays": [0, 0, 0, 0, 0]
    }

    # Scenario 2: High Risk (South Asia, Monsoon, High Qty, Weekend)
    high_risk = {
      "customer_id": 1,
      "product_id": 1,
      "region": "South Asia",
      "market": "Pacific Asia",
      "sales": 5000.0,
      "quantity": 50,
      "shipping_mode": "Standard Class",
      "scheduled_days": 2,
      "order_month": 7,
      "is_weekend": True,
      "is_festival_period": True,
      "is_monsoon_season": True,
      "historical_delays": [2, 5, 3, 4, 2]
    }

    # Scenario 3: Medium Risk
    medium_risk = {
      "customer_id": 1,
      "product_id": 1,
      "region": "Europe",
      "market": "Europe",
      "sales": 500.0,
      "quantity": 5,
      "shipping_mode": "Second Class",
      "scheduled_days": 3,
            "order_month": 10,
      "is_weekend": False,
      "is_festival_period": False,
      "is_monsoon_season": False,
      "historical_delays": [0, 1, 0, 0, 1]
    }

    p1 = get_prediction("Low Risk", low_risk)
    p2 = get_prediction("High Risk", high_risk)
    p3 = get_prediction("Medium Risk", medium_risk)

    if p1 is not None and p2 is not None:
        if abs(p1 - p2) < 0.01:
            print("\nWARNING: Model sensitivity is very low! Predictions are nearly identical.")
        else:
            print("\nSUCCESS: Model shows sensitivity to inputs.")
