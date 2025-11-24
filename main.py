import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from keras import layers, models
from keras.utils import to_categorical
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import os

np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))

output_dir = os.path.join(os.getcwd(), 'outputs')
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory: {output_dir}")

digits = load_digits()
X_original = digits.images
y_original = digits.target

from scipy.ndimage import zoom
X_upsampled = np.array([zoom(img, 28/8, order=1) for img in X_original])
X_upsampled = X_upsampled / 16.0

X_train, X_test, y_train, y_test = train_test_split(
    X_upsampled, y_original, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

y_train_encoded = to_categorical(y_train, 10)
y_test_encoded = to_categorical(y_test, 10)

print(f"\nAfter preprocessing:")
print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")
print(f"Training labels shape: {y_train_encoded.shape}")
print(f"Sample pixel value range: [{X_train.min():.3f}, {X_train.max():.3f}]")

model = models.Sequential([
    # LAYER 1: First Convolutional Block 
    layers.Conv2D(32, kernel_size=(3, 3), activation='relu', 
                  input_shape=(28, 28, 1), name='conv1'),
    
    # LAYER 2: First Pooling Layer 
    layers.MaxPooling2D(pool_size=(2, 2), name='pool1'),
    
    # LAYER 3: Second Convolutional Block 
    layers.Conv2D(64, kernel_size=(3, 3), activation='relu', name='conv2'),
    
    # LAYER 4: Second Pooling Layer 
    layers.MaxPooling2D(pool_size=(2, 2), name='pool2'),

    # LAYER 5: Third Convolutional Block 
    layers.Conv2D(64, kernel_size=(3, 3), activation='relu', name='conv3'),
    
    # LAYER 6: Flatten Layer 
    layers.Flatten(name='flatten'),
    
    # LAYER 7: First Fully Connected Layer 
    layers.Dense(64, activation='relu', name='fc1'),
    
    # LAYER 8: Dropout Layer 
    layers.Dropout(0.5, name='dropout'),
    
    # LAYER 9: Output Layer 
    layers.Dense(10, activation='softmax', name='output')
])

print("\nModel Architecture Summary:")
model.summary()

total_params = model.count_params()
print(f"\nTotal trainable parameters: {total_params:,}")

print("\n" + "="*60)
print("DETAILED LAYER-BY-LAYER BREAKDOWN")
print("="*60)

layer_info = [
    ("INPUT LAYER", "28×28×1", "Grayscale image of handwritten digit"),
    ("CONV2D (conv1)", "26×26×32", "32 filters of 3×3, ReLU activation - detects edges/patterns"),
    ("MAXPOOL2D (pool1)", "13×13×32", "2×2 pooling - reduces spatial dimensions"),
    ("CONV2D (conv2)", "11×11×64", "64 filters of 3×3, ReLU activation - detects complex features"),
    ("MAXPOOL2D (pool2)", "5×5×64", "2×2 pooling - further dimension reduction"),
    ("CONV2D (conv3)", "3×3×64", "64 filters of 3×3, ReLU activation - high-level features"),
    ("FLATTEN (flatten)", "576", "Converts 3D to 1D vector (3×3×64=576)"),
    ("DENSE (fc1)", "64", "Fully connected layer with ReLU"),
    ("DROPOUT (dropout)", "64", "50% dropout for regularization"),
    ("DENSE (output)", "10", "Output layer with softmax - probabilities for 10 classes")
]

for layer_name, output_shape, description in layer_info:
    print(f"{layer_name:20} → {output_shape:15} | {description}")

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train, y_train_encoded,
    batch_size=32,
    epochs=20,
    validation_split=0.15,
    verbose=1
)

test_loss, test_accuracy = model.evaluate(X_test, y_test_encoded, verbose=0)

print(f"\n✓ Test Loss: {test_loss:.4f}")
print(f"✓ Test Accuracy: {test_accuracy*100:.2f}%")

fig = plt.figure(figsize=(16, 10))

ax1 = plt.subplot(2, 2, 1)
ax1.plot(history.history['loss'], label='Training Loss', linewidth=2.5, 
         marker='o', markersize=6, color='#e74c3c')
ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2.5, 
         marker='s', markersize=6, color='#3498db')
ax1.set_xlabel('Epoch', fontsize=13, fontweight='bold')
ax1.set_ylabel('Loss', fontsize=13, fontweight='bold')
ax1.set_title('Model Loss Across Epochs', fontsize=15, fontweight='bold', pad=15)
ax1.legend(fontsize=11, loc='upper right')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xticks(range(0, len(history.history['loss']), 2))

ax2 = plt.subplot(2, 2, 2)
ax2.plot(history.history['accuracy'], label='Training Accuracy', 
         linewidth=2.5, marker='o', markersize=6, color='#27ae60')
ax2.plot(history.history['val_accuracy'], label='Validation Accuracy', 
         linewidth=2.5, marker='s', markersize=6, color='#f39c12')
ax2.set_xlabel('Epoch', fontsize=13, fontweight='bold')
ax2.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
ax2.set_title('Model Accuracy Across Epochs', fontsize=15, fontweight='bold', pad=15)
ax2.legend(fontsize=11, loc='lower right')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xticks(range(0, len(history.history['accuracy']), 2))
ax2.set_ylim([0.5, 1.0])

ax3 = plt.subplot(2, 2, 3)
predictions = model.predict(X_test[:25], verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

mini_grid = np.zeros((5*28, 5*28))
for idx in range(25):
    i, j = idx // 5, idx % 5
    mini_grid[i*28:(i+1)*28, j*28:(j+1)*28] = X_test[idx].reshape(28, 28)

ax3.imshow(mini_grid, cmap='gray')
ax3.set_title('Sample Test Images (5×5 Grid)', fontsize=15, fontweight='bold', pad=15)
ax3.axis('off')

ax4 = plt.subplot(2, 2, 4)
all_predictions = model.predict(X_test, verbose=0)
all_predicted_labels = np.argmax(all_predictions, axis=1)

class_accuracies = []
for digit in range(10):
    mask = y_test == digit
    if mask.sum() > 0:
        acc = (all_predicted_labels[mask] == digit).mean()
        class_accuracies.append(acc)
    else:
        class_accuracies.append(0)

bars = ax4.bar(range(10), class_accuracies, color='#9b59b6', alpha=0.8, edgecolor='black', linewidth=1.5)
ax4.set_xlabel('Digit Class', fontsize=13, fontweight='bold')
ax4.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
ax4.set_title('Per-Class Accuracy', fontsize=15, fontweight='bold', pad=15)
ax4.set_xticks(range(10))
ax4.set_ylim([0, 1.1])
ax4.grid(True, alpha=0.3, axis='y', linestyle='--')

for i, (bar, acc) in enumerate(zip(bars, class_accuracies)):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
output_file = os.path.join(output_dir, 'training_analysis.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_file}")

fig2, axes = plt.subplots(4, 4, figsize=(12, 12))
fig2.suptitle('Detailed Sample Predictions with Confidence Scores', 
              fontsize=16, fontweight='bold', y=0.995)

for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i].reshape(28, 28), cmap='gray')
    
    confidence = predictions[i][predicted_labels[i]] * 100
    true_label = y_test[i]
    pred_label = predicted_labels[i]
    
    top_2_idx = np.argsort(predictions[i])[-2:][::-1]
    top_2_probs = predictions[i][top_2_idx] * 100
    
    color = '#27ae60' if pred_label == true_label else '#e74c3c'
    
    title_text = f'Predicted: {pred_label} ({confidence:.1f}%)\n'
    title_text += f'True Label: {true_label}\n'
    if top_2_probs[1] > 5:
        title_text += f'2nd choice: {top_2_idx[1]} ({top_2_probs[1]:.1f}%)'
    
    ax.set_title(title_text, color=color, fontsize=9, fontweight='bold')
    ax.axis('off')
    
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(3)
        spine.set_visible(True)

plt.tight_layout()
output_file = os.path.join(output_dir, 'detailed_predictions.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_file}")

fig3, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')

ax.text(5, 11.5, 'CNN Architecture for MNIST Digit Recognition', 
        ha='center', fontsize=18, fontweight='bold')

layers_viz = [
    (5, 10, "INPUT\n28×28×1", '#ecf0f1'),
    (5, 9, "Conv2D\n32 filters\n3×3 kernel\nReLU", '#3498db'),
    (5, 8, "MaxPool2D\n2×2", '#9b59b6'),
    (5, 7, "Conv2D\n64 filters\n3×3 kernel\nReLU", '#3498db'),
    (5, 6, "MaxPool2D\n2×2", '#9b59b6'),
    (5, 5, "Conv2D\n64 filters\n3×3 kernel\nReLU", '#3498db'),
    (5, 4, "Flatten\n576 neurons", '#e67e22'),
    (5, 3, "Dense\n64 neurons\nReLU", '#27ae60'),
    (5, 2, "Dropout\n50%", '#e74c3c'),
    (5, 1, "OUTPUT\n10 classes\nSoftmax", '#f39c12'),
]

for x, y, text, color in layers_viz:
    rect = plt.Rectangle((x-1, y-0.3), 2, 0.6, facecolor=color, 
                         edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')
    
    if y > 1:
        ax.arrow(x, y-0.35, 0, -0.25, head_width=0.2, head_length=0.1, 
                fc='black', ec='black', linewidth=2)

ax.text(7.5, 9, 'Feature\nExtraction', ha='center', fontsize=11, 
        style='italic', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
ax.text(7.5, 3, 'Classification', ha='center', fontsize=11, 
        style='italic', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

ax.text(5, 0.2, f'Total Parameters: {total_params:,}', ha='center', 
        fontsize=12, fontweight='bold', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))

output_file = os.path.join(output_dir, 'architecture_diagram.png')
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {output_file}")

print(f"\nModel Performance:")
print(f"   • Final Training Accuracy: {history.history['accuracy'][-1]*100:.2f}%")
print(f"   • Final Validation Accuracy: {history.history['val_accuracy'][-1]*100:.2f}%")
print(f"   • Test Accuracy: {test_accuracy*100:.2f}%")
print(f"\nModel Architecture:")
print(f"   • Total Parameters: {total_params:,}")
print(f"   • Number of Layers: 9")
print(f"   • Training Epochs: 20")
print(f"\nGenerated Files (in '{output_dir}'):")
print(f"   • training_analysis.png - Comprehensive training metrics")
print(f"   • detailed_predictions.png - Sample predictions with confidence")
print(f"   • architecture_diagram.png - Visual model architecture")

model_file = os.path.join(output_dir, 'mnist_cnn_model.keras')
model.save(model_file)
print(f"   • mnist_cnn_model.keras - Saved trained model")

print("done")
print(f"\nAll outputs saved to: {output_dir}")
