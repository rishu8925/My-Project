import cv2
import numpy as np
import os

data_path = "dataset"
people = os.listdir(data_path)

faces = []
labels = []
label_dict = {}

label = 0
IMG_SIZE = 200  # fixed size for all images

for person in people:
    label_dict[label] = person
    person_path = os.path.join(data_path, person)

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # ✅ Resize all images to same size
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        faces.append(img)
        labels.append(label)

    label += 1

faces = np.array(faces)
labels = np.array(labels)

model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, labels)

model.save("face_model.yml")

print("✅ Model trained successfully")
print("Label Dictionary:", label_dict)

