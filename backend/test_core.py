from core import get_face_encoding, check_match

# 1. Learn your face (This simulates "Registration")
print("Processing 'me.jpg'...")
my_encoding = get_face_encoding("../test_images/me.jpg")

# 2. Learn the stranger's face
print("Processing 'elon_musk.jpg'...")
stranger_encoding = get_face_encoding("../test_images/elon_musk.jpg")

if my_encoding is None or stranger_encoding is None:
    print("Error: Could not find faces in one of the images. Check your files.")
    exit()

# 3. The Test: Compare You vs. Stranger
print("\n--- TEST RESULTS ---")
is_match = check_match(my_encoding, stranger_encoding)
print(f"Is 'me' the same person as 'elon_musk'? {is_match}")

# 4. Self Test: Compare You vs. You (Logic check)
is_self_match = check_match(my_encoding, my_encoding)
print(f"Is 'me' the same person as 'me'? {is_self_match}")