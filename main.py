import tensorflow as tf
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# Define the endangered species classes
species = ['Amur Leopard', 'Black Rhino', 'Bornean Orangutan', 'Cross River Gorilla', 'Hawksbill Turtle']
num_classes = len(species)

# Generate synthetic image data (replace with actual image loading and preprocessing)
def generate_synthetic_data(num_samples=100):
    images = []
    labels = []
    for i in range(num_samples):
        # Create a dummy image (e.g., a random color image)
        img = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        images.append(img)

        # Assign a random label (species)
        label = np.random.randint(0, num_classes)
        labels.append(label)

    return np.array(images), np.array(labels)

images, labels = generate_synthetic_data()

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

# Normalize pixel values to be between 0 and 1
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Convert labels to one-hot encoded vectors
y_train = tf.keras.utils.to_categorical(y_train, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)

# Build a simple CNN model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")

# Example prediction (using the first test image)
example_image = X_test[0]
example_image = np.expand_dims(example_image, axis=0)  # Add batch dimension
prediction = model.predict(example_image)
predicted_class = np.argmax(prediction)

print(f"Predicted Species: {species[predicted_class]}")