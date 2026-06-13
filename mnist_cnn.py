# ============================================================
# MNIST Handwritten Digit Classification with CNN
# Using TensorFlow / Keras
# ============================================================

# ---------- STEP 1: Import Libraries ----------
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Check TensorFlow version
print(f"TensorFlow version: {tf.__version__}")

# ---------- STEP 2: Load the MNIST Dataset ----------
print("\n--- Loading MNIST dataset ---")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print(f"Training images shape: {x_train.shape}")  # (60000, 28, 28)
print(f"Training labels shape: {y_train.shape}")  # (60000,)
print(f"Test images shape: {x_test.shape}")       # (10000, 28, 28)
print(f"Test labels shape: {y_test.shape}")       # (10000,)

# ---------- STEP 3: Preprocess the Images ----------
print("\n--- Preprocessing images ---")
# Reshape: add channel dimension (grayscale = 1 channel)
# Normalise: divide by 255 to scale pixel values from [0,255] to [0,1]
x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

print(f"Training images after reshape: {x_train.shape}")  # (60000, 28, 28, 1)
print(f"Test images after reshape: {x_test.shape}")       # (10000, 28, 28, 1)
print(f"Pixel value range: [{x_train.min():.1f}, {x_train.max():.1f}]")

# ---------- STEP 4: Build the CNN Model ----------
print("\n--- Building CNN model ---")
model = models.Sequential([
    # First convolutional layer: 32 filters of size 3x3, ReLU activation
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    
    # Max pooling layer: reduces spatial dimensions by half (2x2 window)
    layers.MaxPooling2D((2, 2)),
    
    # Flatten: converts 2D feature maps into 1D vector
    layers.Flatten(),
    
    # Output layer: 10 neurons (one per digit), softmax for probability distribution
    layers.Dense(10, activation='softmax')
])

# Display model architecture summary
model.summary()

# ---------- STEP 5: Compile the Model ----------
print("\n--- Compiling model ---")
model.compile(
    optimizer='adam',                          # Adaptive learning rate optimiser
    loss='sparse_categorical_crossentropy',    # Suitable for integer labels
    metrics=['accuracy']                       # Track accuracy during training
)

# ---------- STEP 6: Train the Model ----------
print("\n--- Training model ---")
history = model.fit(
    x_train, y_train,
    epochs=5,                 # Pass through entire dataset 5 times
    validation_split=0.1,     # Hold out 10% of training data for validation
    verbose=1                 # Show progress bars
)

# ---------- STEP 7: Evaluate on Test Set ----------
print("\n--- Evaluating on test set ---")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n{'='*50}")
print(f"TEST ACCURACY: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"TEST LOSS: {test_loss:.4f}")
print(f"{'='*50}")

# ---------- STEP 8: Make Predictions ----------
print("\n--- Making predictions on test set ---")
y_pred_probs = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)  # Convert probabilities to class labels

# ---------- STEP 9: Confusion Matrix ----------
print("\n--- Generating confusion matrix ---")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=range(10), yticklabels=range(10))
plt.title('Confusion Matrix - MNIST Digit Classification', fontsize=14)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# ---------- STEP 10: Classification Report ----------
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, 
                            target_names=[str(i) for i in range(10)]))

# ---------- STEP 11: Plot Training Curves ----------
print("\n--- Plotting training history ---")
plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Model Accuracy over Epochs')
plt.legend()
plt.grid(True, alpha=0.3)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], 'b-', label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Model Loss over Epochs')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
plt.show()

# ---------- STEP 12: Visualise Sample Predictions ----------
print("\n--- Displaying sample predictions ---")
plt.figure(figsize=(12, 6))
for i in range(15):
    idx = np.random.randint(0, len(x_test))
    plt.subplot(3, 5, i + 1)
    plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
    true_label = y_test[idx]
    pred_label = y_pred[idx]
    color = 'green' if true_label == pred_label else 'red'
    plt.title(f'True: {true_label} | Pred: {pred_label}', color=color, fontsize=10)
    plt.axis('off')
plt.suptitle('Sample Test Images with Predictions (Green = Correct, Red = Incorrect)', 
             fontsize=12)
plt.tight_layout()
plt.savefig('sample_predictions.png', dpi=150)
plt.show()

# ---------- STEP 13: Save the Model (Optional) ----------
print("\n--- Saving model ---")
model.save('mnist_cnn_model.h5')
print("Model saved as 'mnist_cnn_model.h5'")

print("\n" + "="*50)
print("PROGRAM COMPLETED SUCCESSFULLY!")
print("="*50)