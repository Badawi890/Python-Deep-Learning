import os
import numpy as np
import keras
from tensorflow.keras import layers
import tensorflow as tf
from tensorflow import data as tf_data
import matplotlib.pyplot as plt

img = r"C:\Datasets\PetImages"   # taşındıktan sonra burayı kullan

if not os.path.exists(img):
    print("HATA: PetImages klasörü bulunamadı!")
    exit()

# -------------------------------
# 2. Bozuk dosyaları temizle
# -------------------------------
print("Bozuk resimler temizleniyor...")

num_skipped = 0
for folder_name in ("Cat", "Dog"):
    folder_path = os.path.join(img, folder_name)

    if not os.path.exists(folder_path):
        print(f"Uyarı: {folder_path} klasörü bulunamadı!")
        continue

    for fname in os.listdir(folder_path):
        fpath = os.path.join(folder_path, fname)

        if not os.path.isfile(fpath):
            continue

        is_valid = False
        try:
            with open(fpath, "rb") as fobj:
                header = fobj.read(10)
                if len(header) >= 10:
                    is_valid = b"JFIF" in header
        except Exception:
            pass

        if not is_valid:
            try:
                os.remove(fpath)
                num_skipped += 1
            except Exception as e:
                print(f"Silinemedi: {fpath} - {e}")

print(f"Toplam {num_skipped} bozuk resim silindi.")

# Veri setlerini oluştur
train_ds = tf.keras.utils.image_dataset_from_directory(
    img,
    validation_split=0.2,
    subset="training",
    seed=1337,
    image_size=(180, 180),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    img,
    validation_split=0.2,
    subset="validation",
    seed=1337,
    image_size=(180, 180),
    batch_size=32
)

# Görselleştirme
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):
    for i in range(12):
        ax = plt.subplot(3, 4, i + 1)
        plt.imshow(np.array(images[i]).astype("uint8"))
        plt.title(int(labels[i]))
        plt.axis("off")

plt.show()  # Bu satır eklendi!

print("Sınıflar:", train_ds.class_names)
print("Eğitim örnek sayısı:", len(train_ds.file_paths) if hasattr(train_ds, 'file_paths') else "Bilinmiyor")
print("Doğrulama örnek sayısı:", len(val_ds.file_paths) if hasattr(val_ds, 'file_paths') else "Bilinmiyor")

# Performans için optimizasyon
train_ds = train_ds.prefetch(tf_data.AUTOTUNE)
val_ds = val_ds.prefetch(tf_data.AUTOTUNE)

# Veri artırma (data augmentation)
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.2),
])

plt.figure(figsize=(10, 10))
for images, _ in train_ds.take(1):
    for i in range(9):
        augmented_images = data_augmentation(images)
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(np.array(augmented_images[0]).astype("uint8"))
        plt.axis("off")
plt.show()

augmented_train_ds = train_ds.map(
    lambda x, y: (data_augmentation(x, training=True), y))


def make_model(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)

    # Entry block
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    previous_block_activation = x  # Set aside residual

    for size in [256, 512, 728]:
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)

        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)

        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

        # Project residual
        residual = layers.Conv2D(size, 1, strides=2, padding="same")(
            previous_block_activation
        )
        x = layers.add([x, residual])  # Add back residual
        previous_block_activation = x  # Set aside next residual

    x = layers.SeparableConv2D(1024, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    if num_classes == 2:
        units = 1
    else:
        units = num_classes

    x = layers.Dropout(0.25)(x)
    # We specify activation=None so as to return logits
    outputs = layers.Dense(units, activation=None)(x)
    return keras.Model(inputs, outputs)
image_size=(180, 180)

model = make_model(input_shape=image_size + (3,), num_classes=2)

model.summary()

epochs = 1
callbacks = [

    keras.callbacks.ModelCheckpoint("save_at_{epoch}.keras"),

]

model.compile(

    optimizer=keras.optimizers.Adam(3e-4),

    loss=keras.losses.BinaryCrossentropy(from_logits=True),

    metrics=[keras.metrics.BinaryAccuracy(name="acc")],

)

model.fit(

    train_ds,

    epochs=epochs,

    callbacks=callbacks,

    validation_data=val_ds,

)


img1_path = os.path.join(img, "Cat", "39.jpg")
img1 = keras.utils.load_img(img1_path, target_size=image_size)
plt.imshow(img1)

img_array = keras.utils.img_to_array(img1)
img_array = keras.ops.expand_dims(img_array, 0)  # Create batch axis

predictions = model.predict(img_array)
score = float(keras.ops.sigmoid(predictions[0][0]))
print(f"This image is {100 * (1 - score):.2f}% cat and {100 * score:.2f}% dog.")
# ...existing code...