import face_recognition
import cv2  # OpenCV
import numpy as np
import os

def load_safe_image(image_path):
    print(f"\n--- Loading: {image_path} ---")
    
    # 1. Check if file exists
    if not os.path.exists(image_path):
        print(f"❌ Error: File NOT found at: {image_path}")
        return None

    # 2. Force load as Standard BGR (This strips transparency/Alpha channel automatically)
    img_bgr = cv2.imread(image_path)
    
    if img_bgr is None:
        print("❌ Error: OpenCV could not read the image. File might be corrupted.")
        return None

    # 3. Convert BGR to RGB (Required for face_recognition)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # DIAGNOSTIC: Print the shape. 
    # If it was failing before, you likely had (Height, Width, 4).
    # Now it should guarantee (Height, Width, 3).
    print(f"✅ Image Loaded. Shape: {img_rgb.shape} (Rows, Cols, Channels)")
    
    if img_rgb.shape[2] != 3:
        print("❌ STOP: Image still has wrong channels!")
        return None
        
    return img_rgb

# --- Main Test Logic ---

# Adjust these paths if necessary
path_me = "../test_images/me.jpg"
path_elon = "../test_images/elon_musk.jpg"

img_me = load_safe_image(path_me)
img_elon = load_safe_image(path_elon)

if img_me is not None and img_elon is not None:
    try:
        print("\n--- Encoding Faces ---")
        # Now we pass the "Cleaned" images to the library
        my_encoding = face_recognition.face_encodings(img_me)[0]
        elon_encoding = face_recognition.face_encodings(img_elon)[0]
        print("✅ Encodings generated successfully!")

        print("\n--- Comparing Faces ---")
        results = face_recognition.compare_faces([my_encoding], elon_encoding)
        print(f"Is it the same person? -> {results[0]}")
        
    except IndexError:
        print("❌ Error: No face found in one of the images. Try a photo with a clearer face.")
    except Exception as e:
        print(f"❌ Unexpected Error: {e}")