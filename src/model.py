import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, BatchNormalization
from config import *

def create_lrcn_model():
    model = Sequential()

    # Input Shape: (Sequence_Length, 1280)
    
    # 1. Bidirectional LSTM
    # We wrap LSTM in Bidirectional()
    model.add(Bidirectional(LSTM(64, return_sequences=False), input_shape=(SEQUENCE_LENGTH, 1280)))
    
    # 2. Batch Normalization
    # Helps the model stabilize and learn faster
    model.add(BatchNormalization())
    
    # 3. Dropout
    # Randomly forgets 50% of neurons to prevent memorizing the background
    model.add(Dropout(0.5))
    
    # 4. Dense Layer (The reasoning layer)
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))

    # 5. Classifier
    model.add(Dense(len(CLASSES_LIST), activation='softmax'))

    # Using 'Adam' with a slightly lower learning rate for stability
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    
    model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=["accuracy"])
    return model