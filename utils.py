import os
import face_recognition
import numpy as np
from PIL import Image

DATASET_DIR = "data/students"

def load_known_faces():
    known_encodings = []
    known_names = []

    for person_name in os.listdir(DATASET_DIR):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)

            try:
                # Load image with PIL and force RGB
                pil_image = Image.open(img_path).convert("RGB")

                # Convert to numpy uint8
                image = np.array(pil_image, dtype=np.uint8)

                # 🔑 FORCE contiguous memory (THIS FIXES THE BUG)
                image = np.ascontiguousarray(image)

                encodings = face_recognition.face_encodings(image)

                if len(encodings) == 0:
                    print(f"No face detected in {img_path}")
                    continue

                known_encodings.append(encodings[0])
                known_names.append(person_name)

            except Exception as e:
                print(f"Skipping {img_path}: {e}")

    return known_encodings, known_names
