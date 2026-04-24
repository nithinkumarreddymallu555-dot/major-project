import sys
import subprocess
import os
import getpass

print("--- DOWNLOADING KAGGLE DATASET ---")
print("Because you are on Python 3.13, we must use the official Kaggle API.")
print("We need your Kaggle credentials to download the dataset.")

# Set credentials dynamically so the kaggle API finds them
os.environ['KAGGLE_USERNAME'] = input("Enter your Kaggle Username: ").strip()
os.environ['KAGGLE_KEY'] = getpass.getpass("Enter your Kaggle Key: ").strip()

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except ImportError:
    print("Installing official kaggle package...")
    subprocess.run([sys.executable, "-m", "pip", "install", "kaggle"])
    from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

print("Downloading datasets... this may take a moment.")
api.dataset_download_files('dheerajperumandla/drowsiness-dataset', path='./drowsiness-dataset', unzip=True)
api.dataset_download_files('adinishad/prediction-images', path='./prediction-images', unzip=True)

print("\n--- DATASETS DOWNLOADED, STARTING TRAINING ---")

import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

# Implement the notebook functions to load and process data
def face_for_yawn():
    yaw_no = []
    IMG_SIZE = 145
    categories = ["yawn", "no_yawn"]
    direc="./drowsiness-dataset/train"
    face_cas_path="./prediction-images/haarcascade_frontalface_default.xml"
    
    if not os.path.exists(direc):
        print(f"Error: {direc} not found")
        return []
        
    for category in categories:
        path_link = os.path.join(direc, category)
        class_num1 = categories.index(category)
        for image in os.listdir(path_link):
            image_array = cv2.imread(os.path.join(path_link, image), cv2.IMREAD_COLOR)
            if image_array is None: continue
            face_cascade = cv2.CascadeClassifier(face_cas_path)
            faces = face_cascade.detectMultiScale(image_array, 1.3, 5)
            for (x, y, w, h) in faces:
                img = cv2.rectangle(image_array, (x, y), (x+w, y+h), (0, 255, 0), 2)
                roi_color = img[y:y+h, x:x+w]
                resized_array = cv2.resize(roi_color, (IMG_SIZE, IMG_SIZE))
                yaw_no.append([resized_array, class_num1])
    return yaw_no

def get_data():
    labels = ['Closed', 'Open']
    IMG_SIZE = 145
    data = []
    dir_path="./drowsiness-dataset/train"
    
    if not os.path.exists(dir_path): return []
        
    for label in labels:
        path = os.path.join(dir_path, label)
        class_num = labels.index(label) + 2
        for img in os.listdir(path):
            img_array = cv2.imread(os.path.join(path, img), cv2.IMREAD_COLOR)
            if img_array is None: continue
            resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
            data.append([resized_array, class_num])
    return data

yawn_no_yawn = face_for_yawn()
data = get_data()
yawn_no_yawn.extend(data)
new_data = np.array(yawn_no_yawn)

X = []
y = []
for feature, label in new_data:
    X.append(feature)
    y.append(label)

X = np.array(X)
X = X.reshape(-1, 145, 145, 3)

label_bin = LabelBinarizer()
y = label_bin.fit_transform(y)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.30)

train_generator = ImageDataGenerator(rescale=1/255, zoom_range=0.2, horizontal_flip=True, rotation_range=30)
test_generator = ImageDataGenerator(rescale=1/255)

train_gen = train_generator.flow(X_train, y_train, shuffle=False)
test_gen = test_generator.flow(X_test, y_test, shuffle=False)

model = Sequential()
model.add(Conv2D(32, (3, 3), activation="relu", input_shape=X_train.shape[1:])) # simplified a bit for speed
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(64, (3, 3), activation="relu"))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(128, (3, 3), activation="relu"))
model.add(MaxPooling2D(2, 2))

model.add(Flatten())
model.add(Dropout(0.5))
model.add(Dense(128, activation="relu"))
model.add(Dense(4, activation="softmax"))

model.compile(loss="categorical_crossentropy", metrics=["accuracy"], optimizer="adam")

print("Training model ... this may take some time...")
model.fit(train_gen, epochs=10, validation_data=test_gen, shuffle=True)

model.save("drowiness_new6.h5")
print("\n--- MODEL TRAINED AND SAVED SUCCESSFULLY AS drowiness_new6.h5 ---")
print("You can now resume using the Streamlit app!")
