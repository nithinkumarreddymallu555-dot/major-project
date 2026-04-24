

# --- CELL 0 ---
import requests
from IPython.display import Image

url = 'https://media.giphy.com/media/BwqxBFQprJOTwHtfNE/giphy.gif'
response = requests.get(url)
open('giphy.gif', 'wb').write(response.content)

Image(filename='giphy.gif')


#Tired Driving. (n.d.). [GIF]. Retrieved from https://media.giphy.com/media/BwqxBFQprJOTwHtfNE/giphy.gif


# --- CELL 1 ---
#Importing required libraries.

import numpy as np
import pandas as pd 
import os
import cv2

# --- CELL 2 ---
!pip install opendatasets 
!pip install pandas

# --- CELL 3 ---
import opendatasets as od
import pandas

od.download(
	"https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset")



# --- CELL 4 ---
od.download('https://www.kaggle.com/datasets/adinishad/prediction-images')

# --- CELL 5 ---
labels = os.listdir("./drowsiness-dataset/train")

# --- CELL 6 ---
labels

# --- CELL 7 ---
import matplotlib.pyplot as plt
plt.imshow(plt.imread("./drowsiness-dataset/train/Closed/_20.jpg"))

# --- CELL 8 ---
a = plt.imread("./drowsiness-dataset/train/yawn/15.jpg")

# --- CELL 9 ---
a.shape

# --- CELL 10 ---
plt.imshow(plt.imread("./drowsiness-dataset/train/yawn/109.jpg"))

# --- CELL 11 ---
def face_for_yawn(direc="./drowsiness-dataset/train", face_cas_path="./prediction-images/haarcascade_frontalface_default.xml"):
    yaw_no = []  # create an empty list to store image arrays and their respective class numbers
    IMG_SIZE = 145  # define the size of the image to be resized to
    categories = ["yawn", "no_yawn"]  # define the categories of the images
    for category in categories:
        path_link = os.path.join(direc, category)  # create a path to the directory of each category
        class_num1 = categories.index(category)  # assign a unique class number to each category
        print(class_num1)  # print the class number for debugging purposes
        for image in os.listdir(path_link):  # loop through all the images in the directory
            image_array = cv2.imread(os.path.join(path_link, image), cv2.IMREAD_COLOR)  # read the image and store it as an array
            face_cascade = cv2.CascadeClassifier(face_cas_path)  # load the face cascade classifier
            faces = face_cascade.detectMultiScale(image_array, 1.3, 5)  # detect all faces in the image
            for (x, y, w, h) in faces:  # loop through all the detected faces
                img = cv2.rectangle(image_array, (x, y), (x+w, y+h), (0, 255, 0), 2)  # draw a rectangle around the face
                roi_color = img[y:y+h, x:x+w]  # crop the image to only include the face
                resized_array = cv2.resize(roi_color, (IMG_SIZE, IMG_SIZE))  # resize the cropped image to the desired size
                yaw_no.append([resized_array, class_num1])  # add the resized image and its class number to the list
    return yaw_no  # return the list of resized images and their class numbers


yawn_no_yawn = face_for_yawn()  # call the face_for_yawn function and store the result in yawn_no_yawn variable


# --- CELL 12 ---
# This function is getting data from a directory
# It is using a Haar cascade for face detection and eye detection
# It is resizing the images to a specified size and appending the resized image and its label to a list
# The function returns the list of data
def get_data(dir_path="./drowsiness-dataset/train/", face_cas="./prediction-images/haarcascade_frontalface_default.xml", eye_cas="./prediction-images/haarcascade.xml"):
    # Define the labels for the data
    labels = ['Closed', 'Open']
    # Define the size of the images after resizing
    IMG_SIZE = 145
    # Create an empty list to store the data
    data = []
    # Loop through each label in the labels list
    for label in labels:
        # Define the path to the label's directory
        path = os.path.join(dir_path, label)
        # Get the index of the label in the labels list
        class_num = labels.index(label)
        # Add 2 to the class number to account for the additional classes for face and eyes
        class_num += 2
        # Loop through each image in the label's directory
        for img in os.listdir(path):
            try:
                # Read in the image and resize it
                img_array = cv2.imread(os.path.join(path, img), cv2.IMREAD_COLOR)
                resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                # Append the resized image and its label to the data list
                data.append([resized_array, class_num])
            except Exception as e:
                print(e)
    # Return the list of data
    return data


# --- CELL 13 ---
data_train = get_data()

# --- CELL 14 ---
def append_data():
    # call the `face_for_yawn()` function to get yawning and non-yawning face images
    yaw_no = face_for_yawn()
    
    # call the `get_data()` function to get open and closed eye images
    data = get_data()
    
    # combine the two datasets into a single list using the `extend()` method
    yaw_no.extend(data)
    
    # convert the resulting list to a NumPy array and return it
    return np.array(yaw_no)


# --- CELL 15 ---
new_data = append_data()

# --- CELL 16 ---
# Initialize empty lists to store features and labels
X = []
y = []

# Iterate over each tuple of feature and label in the new_data list
for feature, label in new_data:
    
    # Append the feature to the X list
    X.append(feature)
    
    # Append the label to the y list
    y.append(label)


# --- CELL 17 ---
X = np.array(X)
X = X.reshape(-1, 145, 145, 3)

# --- CELL 18 ---
from sklearn.preprocessing import LabelBinarizer
label_bin = LabelBinarizer()
y = label_bin.fit_transform(y)

# --- CELL 19 ---
y = np.array(y)

# --- CELL 20 ---
from sklearn.model_selection import train_test_split
seed = 42
test_size = 0.30
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=seed, test_size=test_size)

# --- CELL 21 ---
from tensorflow.keras.layers import Input, Lambda, Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.models import Sequential
from keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf

# --- CELL 22 ---
train_generator = ImageDataGenerator(rescale=1/255, zoom_range=0.2, horizontal_flip=True, rotation_range=30)
test_generator = ImageDataGenerator(rescale=1/255)

train_generator = train_generator.flow(np.array(X_train), y_train, shuffle=False)
test_generator = test_generator.flow(np.array(X_test), y_test, shuffle=False)

# --- CELL 23 ---
# Import necessary modules
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Create a Sequential model
model = Sequential()

# Add convolutional layers with ReLU activation and MaxPooling layers
model.add(Conv2D(512, (3, 3), activation="relu", input_shape=X_train.shape[1:]))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(512, (3, 3), activation="relu"))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(256, (3, 3), activation="relu"))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(256, (3, 3), activation="relu"))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(256, (3, 3), activation="relu"))
model.add(MaxPooling2D(2, 2))

# Flatten the output and add a Dropout layer
model.add(Flatten())
model.add(Dropout(0.5))

# Add Dense layers with ReLU activation and a Softmax output layer
model.add(Dense(128, activation="relu"))
model.add(Dense(64, activation="relu"))
model.add(Dense(4, activation="softmax"))

# Compile the model with categorical cross-entropy loss, accuracy metric, and Adam optimizer
model.compile(loss="categorical_crossentropy", metrics=["accuracy"], optimizer="adam")

# Print the model summary
model.summary()


# --- CELL 24 ---
history = model.fit(train_generator, epochs=50, validation_data=test_generator, shuffle=True, validation_steps=len(test_generator))

# --- CELL 25 ---
# Extracting the accuracy and loss values from the training history
accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(len(accuracy))

# Finding the index and value of the highest testing accuracy
max_val_acc = max(val_accuracy)
max_val_acc_index = val_accuracy.index(max_val_acc)
#max and min loss and accuracy values - test and train
min_val_acc = min(val_accuracy)
max_accuracy = max(accuracy)
min_loss =  min(loss)
min_val_loss = min(val_loss)

# Plotting the highest testing accuracy as a point on the accuracy plot
plt.plot(max_val_acc_index, max_val_acc, marker='o', color='blue')

# Plotting the training and testing accuracy over epochs
plt.plot(epochs, accuracy, "g", label="Training Accuracy")
plt.plot(epochs, val_accuracy, "r", label="Testing Accuracy")
plt.legend()
plt.title("Training and Testing Accuracy\nHighest Testing Accuracy: {:.2f}%".format(max_val_acc*100))
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.show()

# Plotting the training and testing loss over epochs
plt.plot(epochs, loss, "g", label="Training loss")
plt.plot(epochs, val_loss, "r", label="Testing loss")
plt.legend()
plt.title("Training and Testing Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()


# --- CELL 26 ---
from tabulate import tabulate

# create a list of lists containing the metric names and their values
table = [["Maximum Testing accuracy:", f"\033[1;32m{max_val_acc:.4f}\033[0m"],
         ["Maximum Training accuracy:", f"\033[1;32m{max_accuracy:.4f}\033[0m"],
         ["Minimum Training Loss:", f"\033[1;31m{min_loss:.4f}\033[0m"],
         ["Minimum Testing Loss:", f"\033[1;31m{min_val_loss:.4f}\033[0m"]]

# print the table using tabulate, with "Metric" and "Value" as headers and "fancy_grid" as the table format
print(tabulate(table, headers=["Metric", "Value"], tablefmt="fancy_grid"))


# --- CELL 27 ---
model.save("drowiness_new6.h5")

# --- CELL 28 ---
model.save("drowiness_new6.model")

# --- CELL 29 ---
test_loss, test_accuracy = model.evaluate(test_generator)
print('Test loss:', test_loss)
print('Test accuracy:', test_accuracy)

# --- CELL 30 ---
# Make predictions on test data
preds = model.predict(X_test)

# Get the index of the predicted class with highest probability for each sample
predicted_classes = preds.argmax(axis=1)


# --- CELL 31 ---
predicted_classes # Get the index of the predicted class with highest probability for each sample


# --- CELL 32 ---
labels_new = ["yawn", "no_yawn", "Closed", "Open"]

# --- CELL 33 ---
from sklearn.metrics import classification_report
print(classification_report(np.argmax(y_test, axis=1), predicted_classes, target_names=labels_new))

# --- CELL 34 ---
from sklearn.metrics import confusion_matrix
import numpy as np

# Assume y_test and predicted_classes are your true and predicted labels, respectively
# labels_new is a list of class names
cm = confusion_matrix(np.argmax(y_test, axis=1), predicted_classes)

# Print the confusion matrix
print(cm)


# --- CELL 35 ---
import matplotlib.pyplot as plt

plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar()
tick_marks = np.arange(len(labels_new))
plt.xticks(tick_marks, labels_new, rotation=90)
plt.yticks(tick_marks, labels_new)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# --- CELL 36 ---
# Define the label names and image size
labels_new = ["yawn", "no_yawn", "Closed", "Open"]
IMG_SIZE = 145

# Define a function to preprocess the image
def prepare(filepath, face_cas="./prediction-images/haarcascade_frontalface_default.xml"):
    # Read in the image
    img_array = cv2.imread(filepath, cv2.IMREAD_COLOR)
    # Normalize the pixel values to be between 0 and 1
    img_array = img_array / 255
    # Resize the image to match the size used during training
    resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    # Reshape the image to match the input shape expected by the model
    return resized_array.reshape(-1, IMG_SIZE, IMG_SIZE, 3)

# Load the trained model
model = tf.keras.models.load_model("./drowiness_new6.h5")


# --- CELL 37 ---
def get_label(prediction_label):
    if prediction_label == 0:
        print("STAY ALERT! YOU'RE DOZING OFF!")
        print("Yawning Detected")
    elif prediction_label == 1:
        print("No Yawning Detected")
    elif prediction_label == 2:
        print("STAY ALERT! YOU'RE DOZING OFF!")
        print("Eyes are closed")
    elif prediction_label == 3:
        print("Eyes are open")
    else:
        raise ValueError("Invalid index")

# --- CELL 38 ---
!pip install playsound==1.2.2

# --- CELL 39 ---
!pip install pygobject

# --- CELL 40 ---
import os
import playsound

# Define a function to play the alarm based on the prediction label
def play_alarm(prediction_label):
    # If the prediction label indicates drowsiness or closed eyes, play the alarm sound
    if prediction_label == 0 or prediction_label == 2:
        # Specify the path of the alarm sound file
        alarm_path = "/content/beep-warning-6387.mp3" 
        # Check if the file exists at the specified path
        if os.path.exists(alarm_path):
            # Play the alarm sound using the playsound library
            playsound.playsound(alarm_path)
            # Print a message indicating that the alarm has been played
            print("ALERT! ALARM PLAYED")
        else:
            # If the file does not exist, print a message indicating that the file is not found
            print("Alarm sound file not found.")


# --- CELL 41 ---
from IPython.display import display, Javascript
from google.colab.output import eval_js
from base64 import b64decode

def take_photo(filename='photo.jpg', quality=0.8):
  js = Javascript('''
    async function takePhoto(quality) {
      const div = document.createElement('div');
      const capture = document.createElement('button');
      capture.textContent = 'Capture';
      div.appendChild(capture);

      const video = document.createElement('video');
      video.style.display = 'block';
      const stream = await navigator.mediaDevices.getUserMedia({video: true});

      document.body.appendChild(div);
      div.appendChild(video);
      video.srcObject = stream;
      await video.play();

      // Resize the output to fit the video element.
      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);

      // Wait for Capture to be clicked.
      await new Promise((resolve) => capture.onclick = resolve);

      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      stream.getVideoTracks()[0].stop();
      div.remove();
      return canvas.toDataURL('image/jpeg', quality);
    }
    ''')
  display(js)
  data = eval_js('takePhoto({})'.format(quality))
  binary = b64decode(data.split(',')[1])
  with open(filename, 'wb') as f:
    f.write(binary)
  return filename

# --- CELL 42 ---
from IPython.display import Image
try:
  filename = take_photo(filename='sample_image.png')
  print('Saved to {}'.format(filename))
  
  # Show the image which was just taken.
  display(Image(filename))
except Exception as err:
  # Errors will be thrown if the user does not have a webcam or if they do not
  # grant the page permission to access it.
  print(str(err))

# --- CELL 43 ---
from google.colab.patches import cv2_imshow
import cv2
img = cv2.imread('sample_image.png', cv2.IMREAD_UNCHANGED)
cv2_imshow(img)


# --- CELL 44 ---

prediction = model.predict([prepare("sample_image.png")])
prediction_label = np.argmax(prediction)

print(prediction_label)
        
get_label(prediction_label)
play_alarm(prediction_label)


# --- CELL 45 ---
import matplotlib.pyplot as plt
plt.imshow(plt.imread("./drowsiness-dataset/train/Closed/_34.jpg"))

# --- CELL 46 ---
prediction = model.predict([prepare("./drowsiness-dataset/train/Closed/_34.jpg")])
prediction_label = np.argmax(prediction)
print(prediction_label)


        
get_label(prediction_label)
play_alarm(prediction_label)

# --- CELL 47 ---
from google.colab import drive
drive.mount('/content/drive')

# --- CELL 48 ---
plt.imshow(plt.imread("./drowsiness-dataset/train/Open/_104.jpg"))

# --- CELL 49 ---
prediction = model.predict([prepare("./drowsiness-dataset/train/Open/_104.jpg")])
prediction_label = np.argmax(prediction)
print(prediction_label)
get_label(prediction_label)
play_alarm(prediction_label)

# --- CELL 50 ---
plt.imshow(plt.imread("./drowsiness-dataset/train/no_yawn/1003.jpg"))

# --- CELL 51 ---
prediction = model.predict([prepare("./drowsiness-dataset/train/no_yawn/1003.jpg")])
prediction_label1 = np.argmax(prediction)
print(np.argmax(prediction))      
get_label(prediction_label1)
play_alarm(prediction_label1)

# --- CELL 52 ---
plt.imshow(plt.imread("./drowsiness-dataset/train/yawn/204.jpg"))

# --- CELL 53 ---
prediction = model.predict([prepare("./drowsiness-dataset/train/yawn/204.jpg")])
np.argmax(prediction)

# --- CELL 54 ---
prediction_label1 = np.argmax(prediction)
print(np.argmax(prediction))
get_label(prediction_label1)
play_alarm(prediction_label1)

# --- CELL 55 ---
from keras.utils.vis_utils import plot_model
plot_model(model, to_file='model_plot.png', show_shapes=True, show_layer_names=True)

# --- CELL 56 ---
!pip install visualkeras

# --- CELL 57 ---
import visualkeras
visualkeras.layered_view(model, legend=True, draw_volume=False)
