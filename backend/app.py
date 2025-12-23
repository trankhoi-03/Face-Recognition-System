from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import face_recognition

# Import our custom modules
from database import save_user, get_all_users, mark_attendance_in_db
from core import check_match

app = Flask(__name__)
CORS(app) # Allow React (Frontend) to talk to Flask (Backend)

def read_image_from_request(file_storage):
    """
    Helper: Converts a Flask file upload directly into an OpenCV image
    without saving it to disk first.
    """
    try:
        # 1. Read the raw bytes from the upload
        in_memory_file = file_storage.read()
        
        # 2. Convert bytes to numpy array (uint8)
        nparr = np.frombuffer(in_memory_file, np.uint8)
        
        # 3. Decode into an image using OpenCV
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # 4. Convert BGR to RGB (Required for face_recognition)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        return rgb_img
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

# --- ENDPOINT 1: REGISTER USER ---
@app.route('/register', methods=['POST'])
def register():
    # 1. Check if data exists
    if 'image' not in request.files or 'name' not in request.form:
        return jsonify({"error": "Missing image or name"}), 400

    name = request.form['name']
    file = request.files['image']

    print(f"--- Registration Request for: {name} ---")

    # 2. Process Image
    img = read_image_from_request(file)
    if img is None:
        return jsonify({"error": "Invalid image format"}), 400

    # 3. Generate Encoding
    # We do this directly here to handle the "No Face Found" error gracefully
    encodings = face_recognition.face_encodings(img)
    
    if len(encodings) == 0:
        return jsonify({"error": "No face detected! Please upload a clear photo."}), 400
    
    # 4. Save to Database
    encoding = encodings[0]
    success = save_user(name, encoding)

    if success:
        return jsonify({"message": f"User {name} registered successfully!"}), 200
    else:
        return jsonify({"error": "Database error"}), 500

# --- ENDPOINT 2: RECOGNIZE & ATTENDANCE ---
@app.route('/mark_attendance', methods=['POST'])
def attendance():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']
    
    # 1. Process Input Image (Webcam Snapshot)
    unknown_img = read_image_from_request(file)
    if unknown_img is None:
        return jsonify({"error": "Could not process image"}), 400

    # 2. Find face in snapshot
    unknown_encodings = face_recognition.face_encodings(unknown_img)
    if len(unknown_encodings) == 0:
        return jsonify({"status": "unknown", "message": "No face detected"}), 200

    unknown_encoding = unknown_encodings[0]

    # 3. Fetch all known users from DB
    users = get_all_users()

    # 4. Compare with everyone
    # (In a real massive system, you'd use a faster search like FAISS, but for <100 users, loop is fine)
    detected_user = None
    
    for user in users:
        is_match = check_match(user['encoding'], unknown_encoding, tolerance=0.5)
        if is_match:
            detected_user = user
            break # Stop after finding the first match

    # 5. Handle Result
    if detected_user:
        # Log to DB
        mark_attendance_in_db(detected_user['id'])
        return jsonify({
            "status": "success",
            "user": detected_user['name'],
            "user_id": detected_user['id']
        }), 200
    else:
        return jsonify({"status": "unknown", "message": "Face not recognized"}), 200

if __name__ == '__main__':
    # Debug=True allows the server to auto-restart when you change code
    app.run(debug=True, port=5000)