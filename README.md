🤖 AI Image Generator using GAN (From Scratch)

This project is a Deep Learning–based AI Image Generator built completely from scratch using Python and PyTorch.

It uses a Generative Adversarial Network (GAN) to generate handwritten digit images by learning patterns from the MNIST dataset.

The goal of this project is to understand how real-world AI image generation works internally without using external APIs or prebuilt generators.

🧠 Project Overview

This project implements two neural networks:

🎨 Generator (Artist)

Takes random noise as input

Learns patterns from dataset

Generates new fake images

🕵️ Discriminator (Police)

Checks if image is real or fake

Trained on real dataset images

Gives feedback to generator

Both networks compete and improve together.
This process allows the generator to create realistic images.

⚙️ Tech Stack

Python

PyTorch

NumPy

Matplotlib

Deep Learning (GAN)

📂 Dataset Used

MNIST Handwritten Digits Dataset

Contains:

60,000 training images

28×28 grayscale images

Digits 0–9

The model learns digit patterns and generates new images.

🚀 How to Run This Project
1. Install libraries
pip install torch torchvision matplotlib numpy

2. Run project
python main.py


The model will:

Load dataset

Train GAN model

Generate new AI image

After training, a generated image will appear.

🧠 Machine Learning Concepts Used

Neural Networks

Generative Adversarial Networks (GAN)

Backpropagation

Loss Functions (Binary Cross Entropy)

Optimizers (Adam)

Deep Learning Training Loop


🎯 Future Improvements

Generate human faces

Generate anime images

Web-based AI image generator

Text-to-image generation

Model optimization

👨‍💻 Author

Digvijay Mali

AI/ML Student exploring Deep Learning and Generative AI.

⭐ Why this project?

This project demonstrates understanding of:

Deep Learning fundamentals

GAN architecture

Training neural networks from scratch

Building real AI models locally

Useful for:

AI/ML internships

Portfolio projects

Interviews

Learning generative AI

🔥 Next Version Coming

Face generator
Anime generator
Web app deployment

Stay tuned.
