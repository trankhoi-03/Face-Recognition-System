import face_recognition
import cv2
import numpy as np
import os

def clean_image(image_path):
    print(f"\n--- Processing: {image_path} ---")
    
    # 1. Load with OpenCV
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Error: File not found or unreadable.")
        return None

    # 2. Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 3. DIAGNOSTIC: Check the original data type
    print(f"   Original dtype: {img.dtype}")
    
    # 4. THE FIX: Force conversion to standard 8-bit Integer
    # This ensures it is not 16-bit, float, or anything else.
    img = np.array(img, dtype=np.uint8)

    # 5. THE FIX: Force memory to be contiguous
    # This rearranges the data in RAM so C++ can read it linearly.
    img = np.ascontiguousarray(img)

    return img

# --- Test ---
try:
    # Use your specific image path
    path_me = "../test_images/me.jpg"
    
    # Clean the image
    me_clean = clean_image(path_me)

    if me_clean is not None:
        print("\n--- Attempting Encoding with Cleaned Data ---")
        # Pass the sanitized image to face_recognition
        encoding = face_recognition.face_encodings(me_clean)[0]
        print(f"✅ SUCCESS! Encoding generated. Length: {len(encoding)}")

except IndexError:
    print("❌ Error: No face found, but the image format was accepted!")
except RuntimeError as e:
    print(f"❌ CRITICAL ERROR: {e}")
    print("If you still see this, the dlib .whl file might be incompatible with your Numpy version.")