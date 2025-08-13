import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import matplotlib.pyplot as plt
import numpy as np
from numpy import expand_dims

import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras import layers

# TODO: Presets: Length, width, batch
IMG_LENGTH = 64
IMG_HIEGHT = 64
BATCH = 1
seed = 420
# TODO create a function that has pre-set augmitaions

#-------------------------- IMAGE STUFF -----------------------


# TODO 1: read in photo
IMG_PATH = './ore_dataset/addy/addy_ore.png'

# TODO 2: load image, print array this uses tensor load_img
img = load_img(IMG_PATH, target_size=(IMG_HIEGHT, IMG_LENGTH))  

# TODO 3: set image to array to confirm the data is the right sizes and channels for model
data = img_to_array(img)                            
print("Array shape:", data.shape)    

#TODO 4: add another number to array shape, this is for batch sizes,ALWAYS set batch size use nupy expand_dims
sample = expand_dims(data, 0)
print("tensor data shape", sample.shape)

plt.imshow(img)                           
plt.axis('off')
plt.show()

# --------------------- AUGMINTATION STUFF ---------------------

#TODO 1: Create the pipeline, use tf.keras layers

# this resizes the image to make them smaller
resize_and_rescale = tf.keras.Sequential([
    layers.Rescaling(1./255)                    # 0–255 -> 0–1
])

#augmentations
data_augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.04),
    layers.RandomZoom(0.2),
    layers.RandomFlip("horizontal"),
    layers.RandomContrast(0.2)
])

#TODO 2: Generate a graph with original and augmented
plt.figure(figsize=(8, 8)) # fig size is the sizes of each image in the array


# Original photo not augmented
plt.subplot(3, 3, 1)
plt.imshow(data.astype("uint8"))   # original (0–255)
plt.title("Original")
plt.axis('off')

prepped = resize_and_rescale(sample) # makes the image to smaller floats (like to decimals)
for i in range(8): # this number is to control how many images show
    aug = data_augmentation(prepped)  # runs the augemation on the image
    img_array = (aug[0].numpy() * 255).astype("uint8")  #  the [0] gives the first image and only image in the batch, 
    plt.subplot(3, 3, i + 2) #how the graph is setup
    plt.imshow(img_array) #imshow is to show the image
    plt.axis('off')

plt.tight_layout()
plt.show()
