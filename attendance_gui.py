import cv2
import os
import csv
import numpy as np
import tkinter as tk
from tkinter import ttk, simpledialog
from datetime import datetime

# ===============================
# PATHS
# ===============================
MODEL_PATH = resource_path("trained_lbph.yml")
LABELS_PATH = resource_path("labels.npy")
CASCADE_PATH = "cascades/haarcascade_frontalface_default.xml"
ATTENDANCE_FILE = "attendance.csv"

def resource_path(relative_path):
    import sys, os
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


# ===============================
# CHECK FILES
# ===============================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("LBPH model not found")

if not os.path.exists(LABELS_PATH):
    raise FileNotFoundError("labels.npy not found")

if not os.path.exists(CASCADE_PATH):
    raise FileNotFoundError("Haar cascade not found")

# ===============================
# LOAD MODEL
# ===============================
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)
labels = np.load(LABELS_PATH, allow_pickle=True).item()
CASCADE_PATH = resource_path("cascades/haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

if face_cascade.empty():
    raise RuntimeError("❌ Haar cascade failed to load")

# ===============================
# ATTENDANCE MEMORY
# ===============================
marked = set()
camera_running = False

if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Name", "Time"])

# ===============================
# TKINTER UI
# ===============================
root = tk.Tk()
root.title("Face Attendance System")
root.geometry("1000x550")

main_frame = ttk.Frame(root)
main_frame.pack(fill="both", expand=True, padx=10, pady=10)

# ===============================
# CAMERA FRAME
# ===============================
camera_frame = ttk.LabelFrame(main_frame, text="Camera")
camera_frame.grid(row=0, column=0, padx=10)

# ===============================
# BUTTON FRAME
# ===============================
button_frame = ttk.Frame(camera_frame)
button_frame.pack(pady=10)

# ===============================
# ATTENDANCE FRAME
# ===============================
attendance_frame = ttk.LabelFrame(main_frame, text="Live Attendance")
attendance_frame.grid(row=0, column=1, padx=10, sticky="ns")

attendance_listbox = tk.Listbox(
    attendance_frame,
    width=30,
    height=22,
    font=("Segoe UI", 12)
)
attendance_listbox.pack(padx=10, pady=10)

# ===============================
# CAMERA
# ===============================
cap = cv2.VideoCapture(0)

def update_camera():
    global camera_running

    if not camera_running:
        root.after(50, update_camera)
        return

    ret, frame = cap.read()
    if not ret:
        root.after(50, update_camera)
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        label_id, confidence = recognizer.predict(face_img)
        name = labels.get(label_id, "Unknown")

        if confidence < 80:
            if name not in marked:
                marked.add(name)
                attendance_listbox.insert(tk.END, f"✔ {name}")

                with open(ATTENDANCE_FILE, "a", newline="") as f:
                    csv.writer(f).writerow(
                        [name, datetime.now().strftime("%H:%M:%S")]
                    )

            text = f"{name} ✔ Attendance marked"
            color = (0, 255, 0)
        else:
            text = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Camera", frame)
    cv2.waitKey(1)
    root.after(10, update_camera)

# ===============================
# BUTTON ACTIONS
# ===============================
def start_camera():
    global camera_running
    camera_running = True

def stop_camera():
    global camera_running
    camera_running = False

def add_student():
    name = simpledialog.askstring("Add Student", "Enter student name:")
    if name:
        os.makedirs(f"data/students/{name}", exist_ok=True)
        tk.messagebox.showinfo(
            "Next Step",
            f"Capture images for {name} then retrain model"
        )

def exit_app():
    cap.release()
    cv2.destroyAllWindows()
    root.destroy()

# ===============================
# BUTTONS
# ===============================
ttk.Button(button_frame, text="▶ Start Camera", command=start_camera).grid(row=0, column=0, padx=5)
ttk.Button(button_frame, text="⏸ Stop Camera", command=stop_camera).grid(row=0, column=1, padx=5)
ttk.Button(button_frame, text="➕ Add Student", command=add_student).grid(row=0, column=2, padx=5)
ttk.Button(button_frame, text="❌ Exit", command=exit_app).grid(row=0, column=3, padx=5)

# ===============================
# START LOOP
# ===============================
update_camera()
root.mainloop()
