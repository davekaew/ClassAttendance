import cv2
import os
import numpy as np

DATASET_DIR = "data/students"
MODEL_PATH = "trained_lbph.yml"
LABELS_PATH = "labels.npy"

def train_model():
    faces = []
    labels = []
    label_map = {}
    current_label = 0

    print("Training LBPH model...")

    for person_name in os.listdir(DATASET_DIR):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        label_map[current_label] = person_name

        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (160, 160))
            faces.append(img)
            labels.append(current_label)

        current_label += 1

    if len(faces) == 0:
        raise RuntimeError("No faces found for training")

    faces = np.array(faces)
    labels = np.array(labels)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, labels)

    recognizer.save(MODEL_PATH)
    np.save(LABELS_PATH, label_map)

    print(f"✅ Training complete. Faces trained: {len(faces)}")
