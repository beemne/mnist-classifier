# MNIST Digit Classification with CNN

## 📌 Overview
This project implements a simple Convolutional Neural Network (CNN) to classify handwritten digits (0-9) from the MNIST dataset.

## 📊 Dataset
The MNIST dataset consists of 60,000 training and 10,000 test images of 28x28 grayscale digits.

## 🧠 Model Architecture
- `Conv2D(32, (3,3), ReLU)`
- `MaxPooling2D((2,2))`
- `Flatten()`
- `Dense(10, Softmax)`

## 🚀 Results
The model achieves a **test accuracy of ~98.9%**.

## 🛠️ How to Run
1.  **Clone the repository**
git clone https://github.com/YOUR_USERNAME/mnist-cnn-classifier.git
cd mnist-cnn-classifier

2.  **Install dependencies**
pip install -r requirements.txt

3.  **Run the script**
python mnist_cnn.py