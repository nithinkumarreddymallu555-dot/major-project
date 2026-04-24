import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

print("Creating a mock model for the Streamlit UI to initialize...")

model = Sequential()

model.add(Conv2D(32, (3, 3), activation="relu", input_shape=(145, 145, 3)))
model.add(MaxPooling2D(2, 2))
model.add(Flatten())

# Add Dense layers with ReLU activation and a Softmax output layer
model.add(Dense(128, activation="relu"))
model.add(Dense(64, activation="relu"))
model.add(Dense(4, activation="softmax"))

model.compile(loss="categorical_crossentropy", metrics=["accuracy"], optimizer="adam")

model.save("drowiness_new6.h5")

print("Mock model generated and saved as drowiness_new6.h5!")
