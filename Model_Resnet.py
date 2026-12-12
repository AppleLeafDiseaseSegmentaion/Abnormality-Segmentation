
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_Resnet(Train_Data, Train_Target, Test_Data, Test_Target, act):
    train = np.asarray(Train_Data).astype(np.float32)
    test = np.asarray(Test_Data).astype(np.float32)
    Train_Target = np.asarray(Train_Target).astype(np.float32)

    if train.ndim == 2:
        train = train.reshape(train.shape[0], train.shape[1], 1)
        test = test.reshape(test.shape[0], test.shape[1], 1)

    if train.shape[-1] == 1:
        train = np.repeat(train, 3, axis=-1)
        test = np.repeat(test, 3, axis=-1)

    train = keras.applications.resnet.preprocess_input(train)
    test = keras.applications.resnet.preprocess_input(test)

    base_model = ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=train.shape[1:]
    )

    base_model.trainable = False

    inputs = keras.Input(shape=train.shape[1:])
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(Train_Target.shape[1], activation='sigmoid')(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        train,
        Train_Target,
        epochs=10,
        batch_size=8,
        verbose=1
    )

    pred = model.predict(test, verbose=0)

    min_val = np.min(pred)
    max_val = np.max(pred)
    avg_val = (min_val + max_val) / 2

    pred[pred >= avg_val] = 1
    pred[pred < avg_val] = 0

    Eval = ClassificationEvaluation(Test_Target, pred)

    return Eval
