
import keras
import tensorflow as tf
import numpy as np
from keras import layers, Model

from Evaluation_All import seg_evaluation


def Dense_Block(x, filters, growth_rate=16):
    features = [x]
    for _ in range(4):
        y = layers.BatchNormalization()(features[-1])
        y = layers.Activation('relu')(y)
        y = layers.Conv2D(growth_rate, 3, padding='same')(y)
        features.append(y)
        x = layers.Concatenate()(features)
        features[-1] = x
    x = layers.Conv2D(filters, 1, padding='same', activation='relu')(x)
    return x


def Model_DU(input_size=(256, 256, 3), num_classes=3, base_filters=64):
    inputs = layers.Input(shape=input_size)

    x1 = Dense_Block(inputs, base_filters)
    p1 = layers.MaxPooling2D(2)(x1)

    x2 = Dense_Block(p1, base_filters * 2)
    p2 = layers.MaxPooling2D(2)(x2)

    x3 = Dense_Block(p2, base_filters * 4)
    p3 = layers.MaxPooling2D(2)(x3)

    x4 = Dense_Block(p3, base_filters * 8)
    p4 = layers.MaxPooling2D(2)(x4)

    bottleneck = Dense_Block(p4, base_filters * 16)

    u4 = layers.UpSampling2D(2)(bottleneck)
    u4 = layers.Concatenate()([u4, x4])
    u4 = Dense_Block(u4, base_filters * 8)

    u3 = layers.UpSampling2D(2)(u4)
    u3 = layers.Concatenate()([u3, x3])
    u3 = Dense_Block(u3, base_filters * 4)

    u2 = layers.UpSampling2D(2)(u3)
    u2 = layers.Concatenate()([u2, x2])
    u2 = Dense_Block(u2, base_filters * 2)

    u1 = layers.UpSampling2D(2)(u2)
    u1 = layers.Concatenate()([u1, x1])
    u1 = Dense_Block(u1, base_filters)

    output = layers.Conv2D(num_classes, 1, activation='softmax', name='segmentation')(u1)

    return Model(inputs, output, name='DenseUNet')


def DenseUnet(Images, GT, HN=None, sol=None):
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
        mask = tf.image.resize(mask[..., np.newaxis].astype(np.float32), (IMG_SIZE, IMG_SIZE), method='nearest').numpy()[..., 0]
        Train_GT.append(mask.astype(np.uint8))

    Train_GT = np.asarray(Train_GT, dtype=np.uint8)

    model = Model_DU((IMG_SIZE, IMG_SIZE, 3), classes, HN)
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
