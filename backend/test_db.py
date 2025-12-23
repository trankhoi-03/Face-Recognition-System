from database import save_user, get_all_users
from core import get_face_encoding

print("--- Processing Image ---")
encoding = get_face_encoding("../test_images/elon_musk.jpg")

if encoding is not None:
    print("--- Saving to DB ---")
    save_user("Elon Musk", encoding)

    print("--- Reading from DB ---")
    users = get_all_users()
    print(f"Total users in DB: {len(users)}")
    print(f"First user: {users[0]['name']}")
else:
    print("Could not process image.")