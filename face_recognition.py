import cv2
import numpy as np

# Load Haarcascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Load trained model
model = cv2.face.LBPHFaceRecognizer_create()
model.read("face_model.yml")

# Names (same order as training)
names = {0: "maa", 1: "Rishu"}

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not opening")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        # resize same as training
        face = cv2.resize(face, (200, 200))

        id, confidence = model.predict(face)

        if confidence < 100:
            name = names.get(id, "Unknown")
        else:
            name = "Unknown"

        cv2.rectangle(frame, (x, y), (x+w, y+h),
                      (0, 255, 0), 2)

        cv2.putText(frame, f"{name}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    # ESC or Q key to exit
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):   # ESC or q
        break

cap.release()
cv2.destroyAllWindows()
