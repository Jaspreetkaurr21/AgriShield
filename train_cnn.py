import os
import tensorflow as tf
from tensorflow.keras import layers, models

print("TensorFlow working!")

# ==========================================
# 1. Configuration & Data Loading
# ==========================================
BASE_DIR = r"E:\pest attack predictor\pest-attack-predictor\pest_image_dataset\classification"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")

BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
EPOCHS = 3 # Kept small for rapid testing

print("Loading training data...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Loading validation data...")
val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"Detected {num_classes} classes: {class_names}")

# Optimize performance (Memory-Safe)
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.shuffle(100).prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

# ==========================================
# ⚡ THE PROTOTYPE TRICK ⚡
# Instead of 1410 steps, we only take 50 steps (1600 images) per epoch.
# This forces the AI to finish training in ~2 minutes!
# ==========================================
print("\n[PROTOTYPE MODE ENABLED] - Drastically reducing dataset size for speed...")
train_dataset = train_dataset.take(50) 
val_dataset = val_dataset.take(10)     

# ==========================================
# 2. Building the CNN Architecture
# ==========================================
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax') 
])

# Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ==========================================
# 3. Training the Model
# ==========================================
print("\nStarting Training... Grab a quick coffee, this will be fast!")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# ==========================================
# 4. Saving the Model
# ==========================================
model.save("pest_cnn_model.h5")
print("\nModel saved successfully as 'pest_cnn_model.h5'!")