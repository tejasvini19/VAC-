from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
import numpy as np

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Scale Features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Convert labels to one-hot encoding
y = to_categorical(y)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build Neural Network
model = Sequential([
    Dense(8, activation='relu', input_shape=(4,)),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')
])

# Compile Model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
model.fit(X_train, y_train, epochs=50, verbose=0)

# Evaluate Model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"Accuracy: {accuracy * 100:.2f}%")

# Prediction
sample = [[6.5, 3.0, 5.8, 2.2]]

sample = scaler.transform(sample)

prediction = model.predict(sample)

classes = ["Setosa", "Versicolor", "Virginica"]

print("Predicted Flower:", classes[np.argmax(prediction)])