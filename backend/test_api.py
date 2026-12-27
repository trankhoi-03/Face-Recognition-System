import os
import requests
from dotenv import load_dotenv

load_dotenv()

# URL of your Flask Server
BASE_URL = "http://127.0.0.1:5000"

def test_register():
    print("\n--- Testing Registration ---")
    # Change this path to a real image
    files = {'image': open('../test_images/me.jpg', 'rb')}
    data = {'name': 'Test User', 'admin_key': os.getenv('ADMIN_KEY', '')}
    
    try:
        response = requests.post(f"{BASE_URL}/register", files=files, data=data)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        files['image'].close()

def test_recognition():
    print("\n--- Testing Recognition ---")
    # Use the SAME image to guarantee a match
    files = {'image': open('../test_images/me.jpg', 'rb')}
    
    try:
        response = requests.post(f"{BASE_URL}/mark_attendance", files=files)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        files['image'].close()

# Run tests
test_register()   # Should return "User registered successfully"
test_recognition() # Should return "status: success" and User Name