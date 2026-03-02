import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True) #Limits Memory Usage to avoid Memory Errors

data_dir = 'Butterfly & Moth Dataset'
dataset_labels_csv = pd.read_csv(f'{data_dir}/butterflies and moths.csv')

species:list[str] = []
species = dataset_labels_csv['labels'].unique() #Retrives the Butterfly and Moth Labels

species = [species.title() for species in species]