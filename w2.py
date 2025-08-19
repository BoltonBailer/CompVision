import os
import matplotlib.pyplot as plt
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from keras import layers
import keras
#added imports 2.4
from keras.layers import Conv2D, MaxPooling2D, BatchNormalization
from keras.layers import Flatten, Dense, Dropout
from keras.models import Sequential
from keras.initializers import HeNormal
#------------
import glob
import PIL

# set random seeds
seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)

data_dir_train = 'cifar10-64/train'
data_dir_test = 'cifar10-64/test'
BATCH = 32
IMG_HEIGHT =64
IMG_WIDTH = 64
#New stuff from 2.4
CHANNELS = 3
EPOCHS = 25
NUM_CLASSES = 10
TRAN_SIZE = 40000

#scaling images 
resize_and_rescale = keras.Sequential([
    layers.Rescaling(1./255)
])

#added a initializer
initializer = HeNormal()

#augmentation, adjust numbers or add layers to change iamges
data_augmentation = keras.Sequential([
    layers.RandomRotation(0.04),
    layers.RandomZoom(width_factor=(-0.05, 0.4), 
                      height_factor=(-0.05, 0.4),
                      fill_mode='nearest'),
    layers.RandomFlip("horizontal"),
    layers.RandomColorDegeneration(.2),
    layers.RandomContrast(0.2),
])

#plot original image and then the 8 augmented
def plot_img(dataset):
    plt.figure(figsize=(6,6))
    class_names = dataset.class_names
    
    for images, labels in dataset.take(5):
        img = resize_and_rescale(images[0]) 
        label = class_names[labels[0]]

        ax = plt.subplot(3, 3, 1)
        plt.imshow(tf.cast(img * 255, tf.uint8))
        plt.title("original")
        plt.axis("off")

        for i in range(8):
            ax = plt.subplot(3, 3, i+2) 
            aug_img = data_augmentation(img)
            plt.imshow(tf.cast(aug_img * 255, tf.uint8))
            plt.title("augmented")
            plt.axis("off")
    
    plt.tight_layout()
    plt.show()

#added function 2.4
def plot_scores(history):
    epochs = range(1, len(history.history['loss']) + 1)
    plt.figure(figsize=(6,6))

    # Loss
    plt.subplot(211)
    plt.title('Cross-entropy loss')
    plt.plot(epochs, history.history['loss'], marker='o', label='train')
    if 'val_loss' in history.history:
        plt.plot(epochs, history.history['val_loss'], marker='o', label='val')
    plt.xlabel('Epoch')
    plt.legend()

    # Accuracy
    plt.subplot(212)
    plt.title('Classification accuracy')
    plt.plot(epochs, history.history['accuracy'], marker='o', label='train')
    if 'val_accuracy' in history.history:
        plt.plot(epochs, history.history['val_accuracy'], marker='o', label='val')
    plt.xlabel('Epoch')
    plt.tight_layout()
    plt.legend()
    plt.show()

# validation/train loader (unchanged)
def ds_train_load(data_dir, height, width, subset=None, batch_size=32):
    if subset:
        return tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset=subset,
            seed=seed,
            image_size=(height, width),
            batch_size=batch_size
        )
    else:
        return tf.keras.utils.image_dataset_from_directory(
            data_dir,
            image_size=(height, width),
            batch_size=batch_size
        )

# test loader (no split, and RETURN it)
def ds_test_load(data_dir, height, width, batch_size=32):
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        seed=seed,
        image_size=(height, width),
        batch_size=batch_size
    )
    return ds



def define_model():
    model = Sequential([
        resize_and_rescale,
        data_augmentation,

        # conv block 1 , added Kernal Initializer to each one and changed last stride to 2
        Conv2D(64, (3, 3), strides=1, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        Conv2D(64, (3, 3), strides=1, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        Conv2D(64, (3, 3), strides=2, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        # MaxPooling2D((2, 2)),

        # conv block 2 double 64
        Conv2D(128, (3, 3), strides=1, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        Conv2D(128, (3, 3), strides=1, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        Conv2D(128, (3, 3), strides=2, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        # MaxPooling2D((2, 2)),

        # conv block 3 double 128
        Conv2D(256, (3, 3), strides=1, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        Conv2D(256, (3, 3), strides=1, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        Conv2D(256, (3, 3), strides=2, activation='relu', padding='same', kernel_initializer=initializer),
        BatchNormalization(),
        # MaxPooling2D((2, 2)),

        #Dense Layer (fully connected)
        Flatten(), #first flatten
        Dense(512, activation='relu', kernel_initializer=initializer), #nurons, and activation type
        Dropout(0.2), # 20 percent of neruons will be remove for generization
        Dense(256, activation='relu', kernel_initializer=initializer), #nurons, and activation type
        Dropout(0.2), # 20 percent of neruons will be remove for generization

        #softmax for probability
        Dense(NUM_CLASSES,activation='softmax')
    ])
    return model

if __name__ == "__main__":
    train_ds = ds_train_load(data_dir_train, IMG_HEIGHT, IMG_WIDTH, "training", BATCH)
    val_ds   = ds_train_load(data_dir_train, IMG_HEIGHT, IMG_WIDTH, "validation", BATCH)
    test_ds  = ds_test_load(data_dir_test,  IMG_HEIGHT, IMG_WIDTH, BATCH)

    model = define_model()
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
    _, acc = model.evaluate(test_ds)
    print(f"Test accuracy: {acc:.3f}")
    plot_scores(history)
