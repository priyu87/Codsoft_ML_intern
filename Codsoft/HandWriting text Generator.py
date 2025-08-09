!pip install tensorflow

# Step 1: Load libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

# Step 2: Load dataset
df = pd.read_csv("A_Z Handwritten Data.csv")
print(f"Dataset Shape: {df.shape}")

# Step 3: Prepare data
X = df.drop('0', axis=1).values
y = df['0'].values

# Normalize and reshape
X = X / 255.0
X = X.reshape(-1, 28, 28, 1)
y_cat = to_categorical(y, num_classes=26)

# Step 4: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)

# Step 5: Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

datagen.fit(X_train)

# Step 6: Build CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(26, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Step 7: Set up model checkpoint to save the best model
checkpoint = ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True, mode='min')

# Step 8: Train model with data augmentation and model checkpoint
model.fit(datagen.flow(X_train, y_train, batch_size=256),
          epochs=10,
          validation_data=(X_test, y_test),
          callbacks=[checkpoint])

# Step 9: Predict example
plt.imshow(X_test[0].reshape(28, 28), cmap='gray')
predicted_class = np.argmax(model.predict(X_test[0:1]))  # Predict the class for the first test image
plt.title(f"Prediction: {chr(predicted_class + 65)}")  # Convert predicted class to corresponding letter
plt.show()




# Evaluate model performance
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Plot loss and accuracy during training
history = model.history

# Plotting the loss
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss during Training')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plotting the accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy during Training')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.show()

# Confusion Matrix
y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap='Blues', xticklabels=range(26), yticklabels=range(26))
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.show()

# Classification Report
print(classification_report(y_true, y_pred))

# Show predictions for a few test examples
num_examples = 5  # Number of examples to display

for i in range(num_examples):
    plt.imshow(X_test[i].reshape(28, 28), cmap='gray')
    predicted_class = np.argmax(model.predict(X_test[i:i+1]))
    true_class = np.argmax(y_test[i])
    plt.title(f"True: {chr(true_class + 65)}, Pred: {chr(predicted_class + 65)}")
    plt.show()

