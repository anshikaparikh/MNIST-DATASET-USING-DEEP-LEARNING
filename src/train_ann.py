import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist


(x_train, y_train), (x_test, y_test) = mnist.load_data()


# Flatten
x_train = x_train.reshape(-1, 28*28).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28*28).astype('float32') / 255.0


y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)


model = Sequential([
Dense(512, activation='relu', input_shape=(28*28,)),
Dropout(0.2),
Dense(256, activation='relu'),
Dropout(0.2),
Dense(10, activation='softmax')
])


model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()


model.fit(x_train, y_train_cat, epochs=10, batch_size=128, validation_split=0.1)


loss, acc = model.evaluate(x_test, y_test_cat)
print('ANN Test accuracy:', acc)


model.save('models/ann_model.h5')