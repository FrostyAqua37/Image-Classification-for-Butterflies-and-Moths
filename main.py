import numpy as np
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
import tensorflow as tf

#Loading training, testing and validation datasets
with open('training_dataset.npy', 'rb') as a, open('testing_dataset.npy', 'rb') as b, open('valid_dataset.npy', 'rb') as c:
    training_images = np.load(a)
    training_labels = np.load(a)

    testing_images = np.load(b)
    testing_labels = np.load(b)

    valid_images = np.load(c)
    valid_labels = np.load(c)


