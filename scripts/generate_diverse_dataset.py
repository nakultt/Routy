"""
Generate Diverse Global Supply Chain Dataset

Creates a realistic supply chain dataset with:
- Diverse sender locations (40+ global hubs)
- Global receiver distribution (25% India focus)
- Comprehensive delay modeling (unpredictable + predictable events)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from math import radians, sin, cos, sqrt, atan2

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# =============================================================================
# GLOBAL LOCATION DATA
# =============================================================================

# Sender Locations (Global Distribution Hubs)
SENDER_HUBS = {
    # Asia (35%)
    "Shanghai": {"country": "China", "lat": 31.2304, "lon": 121.4737, "region": "Eastern Asia", "market": "Pacific Asia"},
    "Shenzhen": {"country": "China", "lat": 22.5431, "lon": 114.0579, "region": "Eastern Asia", "market": "Pacific Asia"},
    "Singapore": {"country": "Singapore", "lat": 1.3521, "lon": 103.8198, "region": "Southeast Asia", "market": "Pacific Asia"},
    "Mumbai": {"country": "India", "lat": 19.0760, "lon": 72.8777, "region": "South Asia", "market": "Pacific Asia"},
    "Chennai": {"country": "India", "lat": 13.0827, "lon": 80.2707, "region": "South Asia", "market": "Pacific Asia"},
    "Busan": {"country": "South Korea", "lat": 35.1796, "lon": 129.0756, "region": "Eastern Asia", "market": "Pacific Asia"},
    "Hong Kong": {"country": "Hong Kong", "lat": 22.3193, "lon": 114.1694, "region": "Eastern Asia", "market": "Pacific Asia"},
    "Ningbo": {"country": "China", "lat": 29.8683, "lon": 121.5440, "region": "Eastern Asia", "market": "Pacific Asia"},
    "Tokyo": {"country": "Japan", "lat": 35.6762, "lon": 139.6503, "region": "Eastern Asia", "market": "Pacific Asia"},
    "Bangkok": {"country": "Thailand", "lat": 13.7563, "lon": 100.5018, "region": "Southeast Asia", "market": "Pacific Asia"},
    "Ho Chi Minh": {"country": "Vietnam", "lat": 10.8231, "lon": 106.6297, "region": "Southeast Asia", "market": "Pacific Asia"},
    "Jakarta": {"country": "Indonesia", "lat": -6.2088, "lon": 106.8456, "region": "Southeast Asia", "market": "Pacific Asia"},
    "Taipei": {"country": "Taiwan", "lat": 25.0330, "lon": 121.5654, "region": "Eastern Asia", "market": "Pacific Asia"},
    "Kaohsiung": {"country": "Taiwan", "lat": 22.6273, "lon": 120.3014, "region": "Eastern Asia", "market": "Pacific Asia"},
    
    # Europe (25%)
    "Rotterdam": {"country": "Netherlands", "lat": 51.9244, "lon": 4.4777, "region": "Western Europe", "market": "Europe"},
    "Hamburg": {"country": "Germany", "lat": 53.5511, "lon": 9.9937, "region": "Western Europe", "market": "Europe"},
    "Antwerp": {"country": "Belgium", "lat": 51.2194, "lon": 4.4025, "region": "Western Europe", "market": "Europe"},
    "Felixstowe": {"country": "United Kingdom", "lat": 51.9615, "lon": 1.3511, "region": "Northern Europe", "market": "Europe"},
    "Le Havre": {"country": "France", "lat": 49.4944, "lon": 0.1079, "region": "Western Europe", "market": "Europe"},
    "Barcelona": {"country": "Spain", "lat": 41.3851, "lon": 2.1734, "region": "Southern Europe", "market": "Europe"},
    "Piraeus": {"country": "Greece", "lat": 37.9422, "lon": 23.6470, "region": "Southern Europe", "market": "Europe"},
    "Gdansk": {"country": "Poland", "lat": 54.3520, "lon": 18.6466, "region": "Eastern Europe", "market": "Europe"},
    "Genoa": {"country": "Italy", "lat": 44.4056, "lon": 8.9463, "region": "Southern Europe", "market": "Europe"},
    "Valencia": {"country": "Spain", "lat": 39.4699, "lon": -0.3763, "region": "Southern Europe", "market": "Europe"},
    
    # Americas (25%)
    "Los Angeles": {"country": "United States", "lat": 34.0522, "lon": -118.2437, "region": "West of USA", "market": "USCA"},
    "New York": {"country": "United States", "lat": 40.7128, "lon": -74.0060, "region": "East of USA", "market": "USCA"},
    "Miami": {"country": "United States", "lat": 25.7617, "lon": -80.1918, "region": "South of USA", "market": "USCA"},
    "Chicago": {"country": "United States", "lat": 41.8781, "lon": -87.6298, "region": "US Center", "market": "USCA"},
    "Houston": {"country": "United States", "lat": 29.7604, "lon": -95.3698, "region": "South of USA", "market": "USCA"},
    "Vancouver": {"country": "Canada", "lat": 49.2827, "lon": -123.1207, "region": "Canada", "market": "USCA"},
    "Sao Paulo": {"country": "Brazil", "lat": -23.5505, "lon": -46.6333, "region": "South America", "market": "LATAM"},
    "Santos": {"country": "Brazil", "lat": -23.9608, "lon": -46.3336, "region": "South America", "market": "LATAM"},
    "Mexico City": {"country": "Mexico", "lat": 19.4326, "lon": -99.1332, "region": "Central America", "market": "LATAM"},
    "Buenos Aires": {"country": "Argentina", "lat": -34.6037, "lon": -58.3816, "region": "South America", "market": "LATAM"},
    
    # Middle East & Africa (15%)
    "Dubai": {"country": "UAE", "lat": 25.2048, "lon": 55.2708, "region": "West Asia", "market": "Africa"},
    "Jeddah": {"country": "Saudi Arabia", "lat": 21.2854, "lon": 39.2376, "region": "West Asia", "market": "Africa"},
    "Cape Town": {"country": "South Africa", "lat": -33.9249, "lon": 18.4241, "region": "Southern Africa", "market": "Africa"},
    "Lagos": {"country": "Nigeria", "lat": 6.5244, "lon": 3.3792, "region": "West Africa", "market": "Africa"},
    "Cairo": {"country": "Egypt", "lat": 30.0444, "lon": 31.2357, "region": "North Africa", "market": "Africa"},
    "Casablanca": {"country": "Morocco", "lat": 33.5731, "lon": -7.5898, "region": "North Africa", "market": "Africa"},
}

# Receiver Cities by Region (with coordinates)
RECEIVER_CITIES = {
    # India (25%) - Major + Tier-2 cities
    "India": [
        {"city": "Mumbai", "lat": 19.0760, "lon": 72.8777, "weight": 15},
        {"city": "Delhi", "lat": 28.7041, "lon": 77.1025, "weight": 15},
        {"city": "Bangalore", "lat": 12.9716, "lon": 77.5946, "weight": 12},
        {"city": "Chennai", "lat": 13.0827, "lon": 80.2707, "weight": 10},
        {"city": "Hyderabad", "lat": 17.3850, "lon": 78.4867, "weight": 10},
        {"city": "Kolkata", "lat": 22.5726, "lon": 88.3639, "weight": 8},
        {"city": "Pune", "lat": 18.5204, "lon": 73.8567, "weight": 7},
        {"city": "Ahmedabad", "lat": 23.0225, "lon": 72.5714, "weight": 5},
        {"city": "Jaipur", "lat": 26.9124, "lon": 75.7873, "weight": 3},
        {"city": "Lucknow", "lat": 26.8467, "lon": 80.9462, "weight": 3},
        {"city": "Coimbatore", "lat": 11.0168, "lon": 76.9558, "weight": 2},
        {"city": "Surat", "lat": 21.1702, "lon": 72.8311, "weight": 2},
        {"city": "Kochi", "lat": 9.9312, "lon": 76.2673, "weight": 2},
        {"city": "Indore", "lat": 22.7196, "lon": 75.8577, "weight": 1},
        {"city": "Nagpur", "lat": 21.1458, "lon": 79.0882, "weight": 1},
        {"city": "Visakhapatnam", "lat": 17.6868, "lon": 83.2185, "weight": 1},
        {"city": "Bhopal", "lat": 23.2599, "lon": 77.4126, "weight": 1},
        {"city": "Chandigarh", "lat": 30.7333, "lon": 76.7794, "weight": 1},
        {"city": "Thiruvananthapuram", "lat": 8.5241, "lon": 76.9366, "weight": 1},
    ],
    
    # Southeast Asia (15%)
    "Southeast Asia": [
        {"city": "Bangkok", "country": "Thailand", "lat": 13.7563, "lon": 100.5018, "weight": 20},
        {"city": "Jakarta", "country": "Indonesia", "lat": -6.2088, "lon": 106.8456, "weight": 18},
        {"city": "Ho Chi Minh City", "country": "Vietnam", "lat": 10.8231, "lon": 106.6297, "weight": 15},
        {"city": "Manila", "country": "Philippines", "lat": 14.5995, "lon": 120.9842, "weight": 15},
        {"city": "Kuala Lumpur", "country": "Malaysia", "lat": 3.1390, "lon": 101.6869, "weight": 12},
        {"city": "Singapore", "country": "Singapore", "lat": 1.3521, "lon": 103.8198, "weight": 10},
        {"city": "Hanoi", "country": "Vietnam", "lat": 21.0285, "lon": 105.8542, "weight": 5},
        {"city": "Surabaya", "country": "Indonesia", "lat": -7.2575, "lon": 112.7521, "weight": 5},
    ],
    
    # East Asia (10%)
    "East Asia": [
        {"city": "Tokyo", "country": "Japan", "lat": 35.6762, "lon": 139.6503, "weight": 25},
        {"city": "Seoul", "country": "South Korea", "lat": 37.5665, "lon": 126.9780, "weight": 20},
        {"city": "Osaka", "country": "Japan", "lat": 34.6937, "lon": 135.5023, "weight": 15},
        {"city": "Hong Kong", "country": "Hong Kong", "lat": 22.3193, "lon": 114.1694, "weight": 15},
        {"city": "Taipei", "country": "Taiwan", "lat": 25.0330, "lon": 121.5654, "weight": 10},
        {"city": "Beijing", "country": "China", "lat": 39.9042, "lon": 116.4074, "weight": 10},
        {"city": "Busan", "country": "South Korea", "lat": 35.1796, "lon": 129.0756, "weight": 5},
    ],
    
    # Europe (20%)
    "Europe": [
        {"city": "London", "country": "United Kingdom", "lat": 51.5074, "lon": -0.1278, "weight": 15},
        {"city": "Paris", "country": "France", "lat": 48.8566, "lon": 2.3522, "weight": 12},
        {"city": "Berlin", "country": "Germany", "lat": 52.5200, "lon": 13.4050, "weight": 10},
        {"city": "Madrid", "country": "Spain", "lat": 40.4168, "lon": -3.7038, "weight": 8},
        {"city": "Milan", "country": "Italy", "lat": 45.4642, "lon": 9.1900, "weight": 8},
        {"city": "Amsterdam", "country": "Netherlands", "lat": 52.3676, "lon": 4.9041, "weight": 7},
        {"city": "Frankfurt", "country": "Germany", "lat": 50.1109, "lon": 8.6821, "weight": 6},
        {"city": "Barcelona", "country": "Spain", "lat": 41.3851, "lon": 2.1734, "weight": 5},
        {"city": "Munich", "country": "Germany", "lat": 48.1351, "lon": 11.5820, "weight": 5},
        {"city": "Rome", "country": "Italy", "lat": 41.9028, "lon": 12.4964, "weight": 5},
        {"city": "Vienna", "country": "Austria", "lat": 48.2082, "lon": 16.3738, "weight": 4},
        {"city": "Warsaw", "country": "Poland", "lat": 52.2297, "lon": 21.0122, "weight": 4},
        {"city": "Prague", "country": "Czech Republic", "lat": 50.0755, "lon": 14.4378, "weight": 4},
        {"city": "Brussels", "country": "Belgium", "lat": 50.8503, "lon": 4.3517, "weight": 4},
        {"city": "Stockholm", "country": "Sweden", "lat": 59.3293, "lon": 18.0686, "weight": 3},
    ],
    
    # Americas (20%)
    "Americas": [
        {"city": "New York", "country": "United States", "lat": 40.7128, "lon": -74.0060, "weight": 15},
        {"city": "Los Angeles", "country": "United States", "lat": 34.0522, "lon": -118.2437, "weight": 12},
        {"city": "Mexico City", "country": "Mexico", "lat": 19.4326, "lon": -99.1332, "weight": 10},
        {"city": "Sao Paulo", "country": "Brazil", "lat": -23.5505, "lon": -46.6333, "weight": 10},
        {"city": "Toronto", "country": "Canada", "lat": 43.6532, "lon": -79.3832, "weight": 8},
        {"city": "Chicago", "country": "United States", "lat": 41.8781, "lon": -87.6298, "weight": 7},
        {"city": "Buenos Aires", "country": "Argentina", "lat": -34.6037, "lon": -58.3816, "weight": 6},
        {"city": "Miami", "country": "United States", "lat": 25.7617, "lon": -80.1918, "weight": 5},
        {"city": "Houston", "country": "United States", "lat": 29.7604, "lon": -95.3698, "weight": 5},
        {"city": "Lima", "country": "Peru", "lat": -12.0464, "lon": -77.0428, "weight": 4},
        {"city": "Bogota", "country": "Colombia", "lat": 4.7110, "lon": -74.0721, "weight": 4},
        {"city": "Santiago", "country": "Chile", "lat": -33.4489, "lon": -70.6693, "weight": 4},
        {"city": "Vancouver", "country": "Canada", "lat": 49.2827, "lon": -123.1207, "weight": 4},
        {"city": "Montreal", "country": "Canada", "lat": 45.5017, "lon": -73.5673, "weight": 3},
        {"city": "Atlanta", "country": "United States", "lat": 33.7490, "lon": -84.3880, "weight": 3},
    ],
    
    # Middle East & Africa (10%)
    "Middle East Africa": [
        {"city": "Dubai", "country": "UAE", "lat": 25.2048, "lon": 55.2708, "weight": 20},
        {"city": "Cairo", "country": "Egypt", "lat": 30.0444, "lon": 31.2357, "weight": 15},
        {"city": "Nairobi", "country": "Kenya", "lat": -1.2921, "lon": 36.8219, "weight": 12},
        {"city": "Lagos", "country": "Nigeria", "lat": 6.5244, "lon": 3.3792, "weight": 12},
        {"city": "Johannesburg", "country": "South Africa", "lat": -26.2041, "lon": 28.0473, "weight": 10},
        {"city": "Riyadh", "country": "Saudi Arabia", "lat": 24.7136, "lon": 46.6753, "weight": 8},
        {"city": "Tel Aviv", "country": "Israel", "lat": 32.0853, "lon": 34.7818, "weight": 6},
        {"city": "Casablanca", "country": "Morocco", "lat": 33.5731, "lon": -7.5898, "weight": 5},
        {"city": "Cape Town", "country": "South Africa", "lat": -33.9249, "lon": 18.4241, "weight": 5},
        {"city": "Accra", "country": "Ghana", "lat": 5.6037, "lon": -0.1870, "weight": 4},
        {"city": "Addis Ababa", "country": "Ethiopia", "lat": 9.0320, "lon": 38.7469, "weight": 3},
    ],
}

# Region weights (should sum to 100)
REGION_WEIGHTS = {
    "India": 25,
    "Southeast Asia": 15,
    "East Asia": 10,
    "Europe": 20,
    "Americas": 20,
    "Middle East Africa": 10,
}

# =============================================================================
# DISRUPTION DEFINITIONS
# =============================================================================

DISRUPTIONS = {
    # Unpredictable Events
    "suez_canal_closure": {
        "type": "chokepoint",
        "delay_range": (14, 45),
        "probability": 0.05,
        "affected_routes": ["Europe-Asia", "Middle East-Europe", "Africa-Asia"],
        "description": "Suez Canal blocked",
    },
    "red_sea_crisis": {
        "type": "chokepoint", 
        "delay_range": (10, 30),
        "probability": 0.08,
        "affected_routes": ["Europe-Asia", "Middle East-Europe"],
        "description": "Red Sea conflict affecting Bab el-Mandeb",
    },
    "panama_canal_drought": {
        "type": "chokepoint",
        "delay_range": (7, 21),
        "probability": 0.03,
        "affected_routes": ["Americas-Asia", "Americas-Pacific"],
        "description": "Panama Canal water level restrictions",
    },
    "cyclone_bay_of_bengal": {
        "type": "weather",
        "delay_range": (3, 14),
        "probability": 0.15,
        "months": [4, 5, 6, 10, 11, 12],
        "affected_regions": ["South Asia", "Southeast Asia"],
        "description": "Cyclone in Bay of Bengal",
    },
    "typhoon_pacific": {
        "type": "weather",
        "delay_range": (5, 21),
        "probability": 0.12,
        "months": [6, 7, 8, 9, 10, 11],
        "affected_regions": ["Eastern Asia", "Southeast Asia"],
        "description": "Typhoon in Western Pacific",
    },
    "port_congestion": {
        "type": "congestion",
        "delay_range": (2, 7),
        "probability": 0.25,
        "affected_hubs": ["Shanghai", "Los Angeles", "Rotterdam", "Singapore"],
        "description": "Major port congestion",
    },
    "forest_fire": {
        "type": "disaster",
        "delay_range": (2, 10),
        "probability": 0.08,
        "months": [6, 7, 8, 9, 10, 11, 12, 1],
        "affected_regions": ["West of USA", "Southern Europe", "Southeast Asia"],
        "description": "Forest fire affecting logistics",
    },
    
    # Predictable Events
    "diwali": {
        "type": "festival",
        "delay_range": (2, 5),
        "probability": 0.8,
        "months": [10, 11],
        "affected_regions": ["South Asia"],
        "description": "Diwali festival surge",
    },
    "durga_puja": {
        "type": "festival",
        "delay_range": (3, 7),
        "probability": 0.7,
        "months": [9, 10],
        "affected_regions": ["South Asia"],
        "description": "Durga Puja festival",
    },
    "monsoon_sw": {
        "type": "weather",
        "delay_range": (3, 10),
        "probability": 0.6,
        "months": [6, 7, 8, 9],
        "affected_regions": ["South Asia"],
        "description": "Southwest monsoon",
    },
    "monsoon_ne": {
        "type": "weather",
        "delay_range": (2, 7),
        "probability": 0.5,
        "months": [10, 11, 12],
        "affected_regions": ["South Asia"],
        "description": "Northeast monsoon (Tamil Nadu)",
    },
    "chinese_new_year": {
        "type": "festival",
        "delay_range": (7, 14),
        "probability": 0.9,
        "months": [1, 2],
        "affected_regions": ["Eastern Asia", "Southeast Asia"],
        "description": "Chinese New Year production halt",
    },
    "christmas_holiday": {
        "type": "holiday",
        "delay_range": (3, 7),
        "probability": 0.7,
        "months": [12],
        "affected_regions": ["Europe", "Americas"],
        "description": "Christmas/Holiday season",
    },
}

# Product categories
CATEGORIES = [
    "Electronics", "Apparel", "Furniture", "Food & Beverages", 
    "Automotive Parts", "Pharmaceuticals", "Industrial Equipment",
    "Consumer Goods", "Chemicals", "Textiles"
]

PAYMENT_TYPES = ["DEBIT", "CREDIT", "CASH", "TRANSFER", "PAYMENT"]

SHIPPING_MODES = {
    "Air Express": {"speed_km_day": 8000, "cost_mult": 5.0, "max_distance": None},
    "Air Standard": {"speed_km_day": 5000, "cost_mult": 3.0, "max_distance": None},
    "Ocean": {"speed_km_day": 800, "cost_mult": 1.0, "max_distance": None},
    "Ground": {"speed_km_day": 600, "cost_mult": 1.5, "max_distance": 3000},
    "Rail": {"speed_km_day": 700, "cost_mult": 1.2, "max_distance": 8000},
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two points in km."""
    R = 6371  # Earth's radius in km
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

def get_route_type(sender_market, receiver_region):
    """Determine route type for disruption matching."""
    routes = []
    if sender_market in ["Pacific Asia", "Europe"] or receiver_region in ["South Asia", "Southeast Asia", "Eastern Asia"]:
        routes.append("Europe-Asia")
    if sender_market == "Africa" or receiver_region in ["West Asia"]:
        routes.append("Middle East-Europe")
    if "America" in sender_market or "America" in receiver_region:
        routes.append("Americas-Asia")
    return routes

def select_shipping_mode(distance, is_urgent=False):
    """Select appropriate shipping mode based on distance."""
    if is_urgent and distance > 2000:
        return "Air Express"
    elif distance > 5000:
        return random.choices(
            ["Ocean", "Air Standard"],
            weights=[0.7, 0.3]
        )[0]
    elif distance > 3000:
        return random.choices(
            ["Ocean", "Rail", "Air Standard"],
            weights=[0.5, 0.3, 0.2]
        )[0]
    else:
        return random.choices(
            ["Ground", "Rail", "Ocean"],
            weights=[0.5, 0.3, 0.2]
        )[0]

def calculate_base_transit(distance, mode):
    """Calculate base transit time in days."""
    speed = SHIPPING_MODES[mode]["speed_km_day"]
    base_days = max(1, int(distance / speed))
    # Add processing/handling time
    base_days += random.randint(1, 3)
    return base_days

def check_disruptions(sender_city, receiver_region, order_date, routes):
    """Check for applicable disruptions and calculate delay."""
    month = order_date.month
    disruption_type = "none"
    extra_delay = 0
    risk_score = 0.0
    
    for name, disruption in DISRUPTIONS.items():
        applies = False
        
        # Check chokepoint disruptions
        if disruption["type"] == "chokepoint":
            for route in routes:
                if route in disruption.get("affected_routes", []):
                    applies = True
                    risk_score += 0.1
                    break
        
        # Check weather/festival disruptions
        if "months" in disruption and month in disruption["months"]:
            if "affected_regions" in disruption:
                if receiver_region in disruption["affected_regions"]:
                    applies = True
                    risk_score += 0.05
        
        # Check port congestion
        if disruption["type"] == "congestion":
            if sender_city in disruption.get("affected_hubs", []):
                applies = True
                risk_score += 0.05
        
        # Apply disruption based on probability
        if applies and random.random() < disruption["probability"]:
            delay_min, delay_max = disruption["delay_range"]
            delay = random.randint(delay_min, delay_max)
            if delay > extra_delay:
                extra_delay = delay
                disruption_type = name
    
    return extra_delay, disruption_type, min(1.0, risk_score)

def select_receiver():
    """Select a receiver city based on weighted distribution."""
    # First select region
    regions = list(REGION_WEIGHTS.keys())
    weights = list(REGION_WEIGHTS.values())
    region = random.choices(regions, weights=weights)[0]
    
    # Then select city within region
    cities = RECEIVER_CITIES[region]
    city_weights = [c["weight"] for c in cities]
    city_data = random.choices(cities, weights=city_weights)[0]
    
    return city_data, region

def select_sender():
    """Select a sender hub."""
    hub_name = random.choice(list(SENDER_HUBS.keys()))
    hub_data = SENDER_HUBS[hub_name]
    return hub_name, hub_data

# =============================================================================
# MAIN GENERATION FUNCTION
# =============================================================================

def generate_dataset(num_rows=200000):
    """Generate the diverse supply chain dataset."""
    print(f"Generating {num_rows} rows of supply chain data...")
    
    # Date range: 2018-2023
    start_date = datetime(2018, 1, 1)
    end_date = datetime(2023, 12, 31)
    date_range = (end_date - start_date).days
    
    data = []
    
    for i in range(num_rows):
        if (i + 1) % 50000 == 0:
            print(f"  Generated {i + 1} rows...")
        
        # Select sender and receiver
        sender_city, sender_data = select_sender()
        receiver_data, receiver_region = select_receiver()
        
        # Get coordinates
        sender_lat = sender_data["lat"]
        sender_lon = sender_data["lon"]
        
        # Handle India (no country field in India cities)
        if receiver_region == "India":
            receiver_city = receiver_data["city"]
            receiver_country = "India"
        else:
            receiver_city = receiver_data["city"]
            receiver_country = receiver_data.get("country", receiver_region)
        
        receiver_lat = receiver_data["lat"]
        receiver_lon = receiver_data["lon"]
        
        # Calculate distance
        distance = haversine_distance(sender_lat, sender_lon, receiver_lat, receiver_lon)
        
        # Generate order date
        order_date = start_date + timedelta(days=random.randint(0, date_range))
        
        # Select shipping mode
        is_urgent = random.random() < 0.15
        shipping_mode = select_shipping_mode(distance, is_urgent)
        
        # Calculate scheduled transit time
        scheduled_days = calculate_base_transit(distance, shipping_mode)
        
        # Get route type and check disruptions
        routes = get_route_type(sender_data["market"], receiver_region)
        delay, disruption_type, risk_score = check_disruptions(
            sender_city, receiver_region, order_date, routes
        )
        
        # Calculate actual shipping days
        actual_days = scheduled_days + delay
        
        # Determine if late
        late_delivery = 1 if actual_days > scheduled_days else 0
        delay_days = max(0, actual_days - scheduled_days)
        
        # Generate other fields
        quantity = random.randint(1, 100)
        price = round(random.uniform(10, 5000), 2)
        
        row = {
            "order date (DateOrders)": order_date.strftime("%Y-%m-%d %H:%M"),
            "Order City": sender_city,
            "Order Country": sender_data["country"],
            "Order Region": sender_data["region"],
            "Market": sender_data["market"],
            "Sender_Latitude": sender_lat,
            "Sender_Longitude": sender_lon,
            "Customer City": receiver_city,
            "Customer Country": receiver_country,
            "Latitude": receiver_lat,
            "Longitude": receiver_lon,
            "Shipping Mode": shipping_mode,
            "Days for shipment (scheduled)": scheduled_days,
            "Days for shipping (real)": actual_days,
            "Late_delivery_risk": late_delivery,
            "delay_days": delay_days,
            "disruption_type": disruption_type,
            "route_risk_score": round(risk_score, 3),
            "Category Name": random.choice(CATEGORIES),
            "Product Price": price,
            "Order Item Quantity": quantity,
            "Type": random.choice(PAYMENT_TYPES),
        }
        
        data.append(row)
    
    df = pd.DataFrame(data)
    print(f"Generated {len(df)} rows")
    return df

def validate_dataset(df):
    """Validate dataset diversity."""
    print("\n=== Dataset Validation ===")
    print(f"Total rows: {len(df)}")
    print(f"\nSender diversity:")
    print(f"  - Unique sender countries: {df['Order Country'].nunique()}")
    print(f"  - Unique sender cities: {df['Order City'].nunique()}")
    print(f"\nReceiver diversity:")
    print(f"  - Unique receiver countries: {df['Customer Country'].nunique()}")
    print(f"  - Unique receiver cities: {df['Customer City'].nunique()}")
    print(f"\nIndia focus:")
    india_pct = (df['Customer Country'] == 'India').mean() * 100
    print(f"  - India receivers: {india_pct:.1f}%")
    print(f"\nDelay statistics:")
    print(f"  - Late delivery rate: {df['Late_delivery_risk'].mean() * 100:.1f}%")
    print(f"  - Avg delay (when late): {df[df['delay_days'] > 0]['delay_days'].mean():.1f} days")
    print(f"\nDisruption types:")
    print(df['disruption_type'].value_counts().head(10))
    print(f"\nShipping modes:")
    print(df['Shipping Mode'].value_counts())

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Generate dataset
    df = generate_dataset(200000)
    
    # Validate
    validate_dataset(df)
    
    # Save
    output_path = "DataCoSupplyChainDataset_diverse.csv"
    df.to_csv(output_path, index=False)
    print(f"\n[OK] Dataset saved to {output_path}")
