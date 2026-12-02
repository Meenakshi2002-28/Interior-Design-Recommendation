import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.applications import EfficientNetB3

from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D
)

from tensorflow.keras.models import Model

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)




dataset_path = "dataset"



train_gen = ImageDataGenerator(

    preprocessing_function=preprocess_input,

    validation_split=0.2,

    rotation_range=30,

    zoom_range=0.3,

    width_shift_range=0.2,

    height_shift_range=0.2,

    horizontal_flip=True,

    brightness_range=[0.8, 1.2]
)


val_gen = ImageDataGenerator(

    preprocessing_function=preprocess_input,

    validation_split=0.2
)



train_data = train_gen.flow_from_directory(

    dataset_path,

    target_size=(380, 380),

    batch_size=8,

    class_mode='categorical',

    subset='training'
)



val_data = val_gen.flow_from_directory(

    dataset_path,

    target_size=(380, 380),

    batch_size=8,

    class_mode='categorical',

    subset='validation',

    shuffle=False
)




base_model = EfficientNetB3(

    weights='imagenet',

    include_top=False,

    input_shape=(380, 380, 3)
)




for layer in base_model.layers[:-30]:

    layer.trainable = False



x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.5)(x)

output = Dense(

    train_data.num_classes,

    activation='softmax'

)(x)


model = Model(

    inputs=base_model.input,

    outputs=output
)



model.compile(

    optimizer=Adam(learning_rate=0.0001),

    loss='categorical_crossentropy',

    metrics=['accuracy']
)




early_stop = EarlyStopping(

    monitor='val_loss',

    patience=5,

    restore_best_weights=True
)


lr_reduce = ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.2,

    patience=2
)


history = model.fit(

    train_data,

    validation_data=val_data,

    epochs=10,

    callbacks=[early_stop, lr_reduce]
)




model.save("models/efficientnetb3_trained.h5")

print("\nModel saved successfully!")




loss, accuracy = model.evaluate(val_data)

print(f"\nValidation Accuracy: {accuracy*100:.2f}%")




predictions = model.predict(val_data)

y_pred = np.argmax(predictions, axis=1)




print("\nClassification Report:\n")

print(

    classification_report(

        val_data.classes,

        y_pred,

        target_names=list(
            val_data.class_indices.keys()
        )
    )
)




cm = confusion_matrix(

    val_data.classes,

    y_pred
)




