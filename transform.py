import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import os
import cv2
import random

#Limits Memory Usage to avoid Memory Errors
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

#Retrives the different species in title format
data_dir = 'Butterfly & Moth Dataset'
SPECIES = os.listdir(f'{data_dir}/test')
species = [species.title() for species in SPECIES]

img_size = 50
training_data = []

for species in SPECIES:
    #Path to the different images
    path = os.path.join(f'{data_dir}/valid', species)
    training_labels = SPECIES.index(species)
    for img in os.listdir(path):
        try:
            #Arrays to store and resize images down to 50x50
            img_array = cv2.imread(os.path.join(path, img))
            updated_img = cv2.resize(img_array, (img_size, img_size))
            training_data.append([updated_img, training_labels])
        except Exception as e:
            pass

random.shuffle(training_data)

images = []
labels = np.array([])

for feature, label in training_data:
    images.append(feature)
    labels = np.append(labels, label)

images = np.array(images).reshape(-1, img_size, img_size, 3)

with open('valid_dataset.npy', 'wb') as f:
    np.save(f, images)
    np.save(f, labels)


