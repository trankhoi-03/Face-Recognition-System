import face_recognition
import cv2  # We will use OpenCV to load images safely
import numpy as np

def get_face_encoding(image_path):
    """
    Loads an image, converts it to standard RGB, and returns the face encoding.
    """
    try:
        # 1. Load image using OpenCV (Handles bad formats better than default loader)
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"CRITICAL ERROR: Could not read file at {image_path}. Check if file exists.")
            return None

        # 2. Convert from BGR (OpenCV standard) to RGB (face_recognition standard)
        # This step also drops any Alpha (transparency) channels, fixing your error.
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 3. Find face encodings
        encodings = face_recognition.face_encodings(rgb_img)
        
        if len(encodings) > 0:
            return encodings[0]
        else:
            print(f"Warning: No face found in {image_path}")
            return None
            
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

def check_match(known_encoding, unknown_encoding, tolerance=0.5):
    """
    Compares a known encoding (from DB) with an unknown encoding (from Webcam).
    """
    if known_encoding is None or unknown_encoding is None:
        return False
        
    matches = face_recognition.compare_faces([known_encoding], unknown_encoding, tolerance=tolerance)
    return matches[0]