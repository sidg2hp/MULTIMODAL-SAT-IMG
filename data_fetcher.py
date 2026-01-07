"""
Satellite Image Fetcher with URL Signing and Retries
Integrates their robust fetching methodology for reliability.
"""

import os
import time
import requests
import pandas as pd
import base64
import hashlib
import hmac
import urllib.parse
from pathlib import Path
from tqdm import tqdm
from retrying import retry

# Configuration
GOOGLE_API_KEY = "YOUR_GOOGLE_MAPS_API_KEY_HERE"  
GOOGLE_SIGNING_SECRET = "YOUR_SIGNING_SECRET_HERE"  
ZOOM = 18
SIZE = "400x400"  

# Paths
PROJECT_ROOT = Path(r"C:\Users\SIDDHARTHA\OneDrive\Desktop\CDC_ml")
DATA_DIR = PROJECT_ROOT / "Data"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
IMAGES_TRAIN_DIR = DATA_DIR / "images_train"
IMAGES_TEST_DIR = DATA_DIR / "images_test"

IMAGES_TRAIN_DIR.mkdir(exist_ok=True)
IMAGES_TEST_DIR.mkdir(exist_ok=True)

def sign_url(url: str, secret: str) -> str:
    if not secret:
        return url
    decoded_key = base64.urlsafe_b64decode(secret)
    url_parts = urllib.parse.urlparse(url)
    url_to_sign = url_parts.path + "?" + url_parts.query
    signature = hmac.new(decoded_key, url_to_sign.encode("utf-8"), hashlib.sha1)
    encoded_signature = base64.urlsafe_b64encode(signature.digest()).decode()
    return f"{url}&signature={encoded_signature}"

@retry(stop_max_attempt_number=3, wait_fixed=2000)  # Retries like theirs
def fetch_satellite_image(lat, long, image_id, save_dir):
    base_url = f"https://maps.googleapis.com/maps/api/staticmap?center={lat},{long}&zoom={ZOOM}&size={SIZE}&maptype=satellite&key={GOOGLE_API_KEY}"
    signed_url = sign_url(base_url, GOOGLE_SIGNING_SECRET)
    save_path = save_dir / f"{image_id}.png"
    
    if save_path.exists():
        print(f"Image exists: {save_path}")
        return
    
    response = requests.get(signed_url)
    response.raise_for_status()
    with open(save_path, "wb") as f:
        f.write(response.content)
    print(f"Saved: {save_path}")
    time.sleep(0.5)  # Rate limit

def process_dataset(csv_path, images_dir):
    df = pd.read_csv(csv_path)
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Fetching {csv_path.stem} images"):
        fetch_satellite_image(row["lat"], row["long"], row["id"], images_dir)

if __name__ == "__main__":
    process_dataset(TRAIN_CSV, IMAGES_TRAIN_DIR)
    process_dataset(TEST_CSV, IMAGES_TEST_DIR)