import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# ==========================================
# 1. Your Exact Folder Paths
# ==========================================
TRAIN_DIR = r"E:\pest attack predictor\pest-attack-predictor\pest_image_dataset\classification\train"
VAL_DIR = r"E:\pest attack predictor\pest-attack-predictor\pest_image_dataset\classification\val"

IMG_SIZE = (224, 224) 
BATCH_SIZE = 32
EPOCHS = 15 

# ==========================================
# 2. Prevent the "10 comes before 2" Sorting Bug
# ==========================================
# Count how many folders are in the train directory
total_classes = len([name for name in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, name))])

# Force exact numerical ordering: ['0', '1', '2', '3', ... '20']
ordered_folder_names = [str(i) for i in range(total_classes)]

# ==========================================
# 3. Load the Dataset
# ==========================================
print("Loading Training Data...")
train_dataset = image_dataset_from_directory(
    TRAIN_DIR,
    labels='inferred',
    label_mode='int',
    class_names=ordered_folder_names, # <--- THIS FIXES THE SORTING BUG
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

print("Loading Validation Data...")
val_dataset = image_dataset_from_directory(
    VAL_DIR,
    labels='inferred',
    label_mode='int',
    class_names=ordered_folder_names,
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

print(f"\nSuccessfully loaded {total_classes} strictly ordered folders.\n")

# Optimize loading speed
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 4. Data Augmentation & Model Build
# ==========================================
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip('horizontal'),
  tf.keras.layers.RandomRotation(0.2),
  tf.keras.layers.RandomZoom(0.2),
])

base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False 

inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.2)(x)

outputs = Dense(total_classes, activation='softmax')(x)
model = Model(inputs, outputs)

# ==========================================
# 5. Compile and Train
# ==========================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint('pest_vision_model.keras', save_best_only=True, monitor='val_accuracy')
]

print("\nStarting AI Training Process...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\nSUCCESS! Model saved as 'pest_vision_model.keras'")
print("Note: In your Flask app, we will use your 'classes' text file to translate the numbers back into pest names!")