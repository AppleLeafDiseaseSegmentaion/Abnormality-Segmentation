import keras
import tensorflow as tf
import numpy as np
from keras import layers, Model

from Evaluation_All import seg_evaluation


def Model_UNet(input_size=(256, 256, 3), num_classes=3, base_filters=64):
    inputs = layers.Input(shape=input_size)

    c1 = layers.Conv2D(base_filters, 3, padding='same', activation='relu')(inputs)
    c1 = layers.Conv2D(base_filters, 3, padding='same', activation='relu')(c1)
    p1 = layers.MaxPooling2D(2)(c1)

    c2 = layers.Conv2D(base_filters * 2, 3, padding='same', activation='relu')(p1)
    c2 = layers.Conv2D(base_filters * 2, 3, padding='same', activation='relu')(c2)
    p2 = layers.MaxPooling2D(2)(c2)

    c3 = layers.Conv2D(base_filters * 4, 3, padding='same', activation='relu')(p2)
    c3 = layers.Conv2D(base_filters * 4, 3, padding='same', activation='relu')(c3)
    p3 = layers.MaxPooling2D(2)(c3)

    c4 = layers.Conv2D(base_filters * 8, 3, padding='same', activation='relu')(p3)
    c4 = layers.Conv2D(base_filters * 8, 3, padding='same', activation='relu')(c4)

    u1 = layers.UpSampling2D(2)(c4)
    u1 = layers.Conv2D(base_filters * 4, 3, padding='same', activation='relu')(u1)
    u1 = layers.Concatenate()([u1, c3])
    c5 = layers.Conv2D(base_filters * 4, 3, padding='same', activation='relu')(u1)
    c5 = layers.Conv2D(base_filters * 4, 3, padding='same', activation='relu')(c5)

    u2 = layers.UpSampling2D(2)(c5)
    u2 = layers.Conv2D(base_filters * 2, 3, padding='same', activation='relu')(u2)
    u2 = layers.Concatenate()([u2, c2])
    c6 = layers.Conv2D(base_filters * 2, 3, padding='same', activation='relu')(u2)
    c6 = layers.Conv2D(base_filters * 2, 3, padding='same', activation='relu')(c6)

    u3 = layers.UpSampling2D(2)(c6)
    u3 = layers.Conv2D(base_filters, 3, padding='same', activation='relu')(u3)
    u3 = layers.Concatenate()([u3, c1])
    c7 = layers.Conv2D(base_filters, 3, padding='same', activation='relu')(u3)
    c7 = layers.Conv2D(base_filters, 3, padding='same', activation='relu')(c7)

    output = layers.Conv2D(num_classes, 1, activation='softmax', name='segmentation')(c7)

    return Model(inputs, output, name='UNet')


def Unet(Images, GT, HN=None, sol=None):
    if sol is None:
        sol = [4, 50, 0, 5, 0]
    if HN is None:
        HN = 64

    IMG_SIZE = 256
    classes = 3
    optimizers = ['SGD', 'Adam', 'RMSprop', 'Adagrad', 'Adadelta']

    Images = np.asarray(Images)
    GT = np.asarray(GT)

    Train_X = tf.image.resize(Images.astype(np.float32), (IMG_SIZE, IMG_SIZE)).numpy()

    if Train_X.max() > 1:
        Train_X /= 255.0

    if GT.ndim == 4 and GT.shape[-1] == 1:
        GT = GT[..., 0]

    if GT.ndim == 4 and GT.shape[-1] == classes:
        GT = np.argmax(GT, axis=-1)

    if GT.ndim == 2:
        GT = GT[np.newaxis, ...]

    Train_GT = []

    for mask in GT:
        mask = tf.image.resize(
            mask[..., np.newaxis].astype(np.float32),
            (IMG_SIZE, IMG_SIZE),
            method='nearest'
        ).numpy()[..., 0]
        Train_GT.append(mask.astype(np.uint8))

    Train_GT = np.asarray(Train_GT, dtype=np.uint8)

    model = Model_UNet((IMG_SIZE, IMG_SIZE, 3), classes, HN)

    model.compile(
        optimizer=keras.optimizers.get(optimizers[int(sol[2])]),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(Train_X, Train_GT, epochs=int(sol[1]), batch_size=2, verbose=1)

    Predict = model.predict(Train_X, verbose=0)

    pred = np.argmax(Predict, axis=-1).astype(np.uint8)
    test_target = Train_GT
    Segmented_Images = pred

    Eval = seg_evaluation(test_target, pred)

    return Eval, Segmented_Images
