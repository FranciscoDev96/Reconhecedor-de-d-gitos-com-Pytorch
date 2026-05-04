# MNIST Digit Classifier (GUI)

Neural network built with PyTorch to recognize handwritten digits (0–9), with a simple graphical interface using Tkinter.

## What it does

- Trains a neural network on the MNIST dataset  
- Loads a pre-trained model for inference  
- Allows users to draw digits in a GUI  
- Predicts the drawn digit in real time  

## Tech Stack

- Python  
- PyTorch  
- Tkinter  
- NumPy  

## How to run

### 1. Install dependencies

```bash
pip install -r requirements.txt

```

### 2. Run the application (GUI)

```bash

python mnist_gui.py

```

### 3. (Optional) Train the model

```bash

python train_mnist.py

```

## Example

User draws a digit in the interface and the model will predict the number

Example output: 

Predicted digit: 7

## Project Structure

.
├── mnist_gui.py        # GUI application
├── train_mnist.py      # Training script
├── mnist_model.pth     # Saved model
├── requirements.txt


## Status

- [X] Model training implemented
- [X] Pre-trained model available
- [X] GUI for real-time digit recognition
- [ ] Improving accuracy and UI

## Notes

- The model file (mnist_model.pth) is already included for quick testing
- Training can be run again if needed
- Performance may vary depending on environment

## Context

This project was developed as part of my studies in machine learning, focusing on neural networks and practical implementation with PyTorch, incluidng a simple user interface for interaction.
