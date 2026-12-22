from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import face_recognition
import time
import faiss

from database import save_user, get_all_users, mark_attendance_in_db


USERS_CACHE = []
LAST_ATTENDANCE = {}
COOLDOWN_TIME = 60

VECTOR_DIMENSION = 128  
faiss_index = faiss.IndexFlatL2(VECTOR_DIMENSION)  
user_id_map = []
app = Flask(__name__)
CORS(app) 

def build_faiss_index(users_from_db):
    global faiss_index, user_id_map
    faiss_index.reset()
    user_id_map = []
    
    if not users_from_db:
        return
        
    encodings = [user['encoding'] for user in users_from_db]
    encodings_matrix = np.array(encodings).astype('float32')
    
    user_id_map = [user['id'] for user in users_from_db]
    
    faiss_index.add(encodings_matrix)
    print(f">>> Đã nạp {faiss_index.ntotal} vectors vào FAISS.")


def read_image_from_request(file_storage):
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
    locations = face_recognition.face_locations(img, number_of_times_to_upsample=2)
    encodings = face_recognition.face_encodings(img, known_face_locations=locations)
    
    if len(encodings) == 0:
        return jsonify({"error": "No face detected! Please upload a clear photo."}), 400
    
    # 4. Save to Database
    encoding = encodings[0]
    success = save_user(name, encoding)

    if success:
        global USERS_CACHE
        USERS_CACHE = get_all_users() 
        build_faiss_index(USERS_CACHE)  
        return jsonify({"message": f"User {name} registered successfully!"}), 200
    else:
        return jsonify({"error": "Database error"}), 500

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
    locations = face_recognition.face_locations(unknown_img, number_of_times_to_upsample=2)
    unknown_encodings = face_recognition.face_encodings(unknown_img, known_face_locations=locations)
    if len(unknown_encodings) == 0:
        return jsonify({"status": "no_face", "message": "No face detected"}), 200

    unknown_encoding = unknown_encodings[0]

    # 3. Use FAISS to find faster instead of looping through all users
    global faiss_index, USERS_CACHE
    
    # Automatically take data from DB and load in FAISS if the memory is empty 
    if faiss_index.ntotal == 0:
        USERS_CACHE = get_all_users()
        build_faiss_index(USERS_CACHE)

    detected_user = None

    if faiss_index.ntotal > 0:
        query_vector = np.array([unknown_encoding]).astype('float32')

        # Find a close match (k=1)
        k = 1
        distances, indices = faiss_index.search(query_vector, k)

        # Extract the L2 distance (squared) and the index of the matched user
        distance = distances[0][0]
        matched_idx = indices[0][0]

        print(f">>> FAISS Distance (Squared L2): {distance} | Matched Index: {matched_idx}")

        if distance <= 0.36 and matched_idx != -1:
            detected_user = USERS_CACHE[matched_idx]

    # 4. Handle Result
    if detected_user:
        user_id = detected_user['id']
        current_time = time.time()
        
        if user_id not in LAST_ATTENDANCE or (current_time - LAST_ATTENDANCE[user_id] > COOLDOWN_TIME):
            if not mark_attendance_in_db(user_id):
                return jsonify({"status": "error", "message": "Could not save attendance"}), 500
            LAST_ATTENDANCE[user_id] = current_time
            print(f">>> Đã ghi DB thành công cho User ID: {user_id}")
        else:
            print(f">>> Bỏ qua ghi DB. User {user_id} đang trong thời gian cooldown.")

        return jsonify({
            "status": "success",
            "user": detected_user['name'],
            "user_id": user_id
        }), 200
    else:
        return jsonify({"status": "unknown", "message": "Face not recognized"}), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)