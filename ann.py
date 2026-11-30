#verify tensor flow installation

import tensorflow as tf

print("Tensorflow version: ",tf.__version__)

# lets create simple ann

import numpy as np

#train data
X=np.array([1,2,3,4,5],dtype=float)
Y=np.array([3,5,7,9,11],dtype=float)

#create neural network

model = tf.keras.Sequential([
    tf.keras.layers.Dense(units=1, input_shape=[1])
])

# Compile model
model.compile(
    optimizer="sgd",
    loss="mean_squared_error"
)

# Train model
model.fit(X, Y, epochs=500, verbose=0)

# Make prediction
prediction = model.predict(np.array([6.0]))

print("Prediction:", prediction[0][0])
