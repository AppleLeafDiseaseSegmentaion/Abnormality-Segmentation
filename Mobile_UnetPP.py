import keras
import tensorflow as tf
import numpy as np
from keras import layers, Model

from Evaluation_All import seg_evaluation


def Model_MobileUNetPlusPlus(input_size=(256, 256, 3), num_classes=3, base_filters=64):
    inputs = layers.Input(shape=input_size)

    def conv_block(x, filters):
        x = layers.DepthwiseConv2D(3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 1, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        return layers.ReLU()(x)

    x00 = layers.Conv2D(base_filters, 3, padding='same', activation='relu')(inputs)
    x00 = conv_block(x00, base_filters)
    x10 = layers.MaxPooling2D(2)(x00)
    x10 = conv_block(x10, base_filters * 2)

    x20 = layers.MaxPooling2D(2)(x10)
    x20 = conv_block(x20, base_filters * 4)

    x30 = layers.MaxPooling2D(2)(x20)
    x30 = conv_block(x30, base_filters * 8)

    x01 = layers.UpSampling2D(2)(x10)
    x01 = layers.Concatenate()([x00, x01])
    x01 = conv_block(x01, base_filters)

    x11 = layers.UpSampling2D(2)(x20)
    x11 = layers.Concatenate()([x10, x11])
    x11 = conv_block(x11, base_filters * 2)

    x21 = layers.UpSampling2D(2)(x30)
    x21 = layers.Concatenate()([x20, x21])
    x21 = conv_block(x21, base_filters * 4)

    x02 = layers.UpSampling2D(2)(x11)
    x02 = layers.Concatenate()([x00, x01, x02])
    x02 = conv_block(x02, base_filters)

    x12 = layers.UpSampling2D(2)(x21)
    x12 = layers.Concatenate()([x10, x11, x12])
    x12 = conv_block(x12, base_filters * 2)

    x03 = layers.UpSampling2D(2)(x12)
    x03 = layers.Concatenate()([x00, x01, x02, x03])
    x03 = conv_block(x03, base_filters)

    output = layers.Conv2D(num_classes, 1, activation='softmax', name='segmentation')(x03)

    return Model(inputs, output, name='MobileUNetPlusPlus')


def Mobile_UnetPP(Images, GT, HN=None, sol=None):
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

    model = Model_MobileUNetPlusPlus((IMG_SIZE, IMG_SIZE, 3), classes, HN)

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