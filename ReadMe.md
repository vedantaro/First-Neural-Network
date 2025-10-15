# First Neural Network

## Overview
I built this Neural Network from scratch to better understand how everything works at the basic level. And honestly, it was really hard to get everything right. The math involved is super important!

This project predicts whether you will "Pass" or "Fail" based on how many hours you study and how many hours you sleep. It's not the best code out there, but it works for a beginner who wants to learn how neural networks function.

## Table Of Contents
- [First Neural Network](#first-neural-network)
  - [Overview](#overview)
  - [Table Of Contents](#table-of-contents)
  - [Installation](#installation)
  - [Documentation](#documentation)
    - [Data](#data)
    - [Weights](#weights)
    - [Bias](#bias)
    - [Sigmoid (Activation Function)](#sigmoid-activation-function)
    - [Binary Cross Entropy (Loss Function)](#binary-cross-entropy-loss-function)
    - [Gradient Descent (Logistic Regression)](#gradient-descent-logistic-regression)
    - [User Input](#user-input)

## Installation
1. Install [Python](https://www.python.org/downloads/) on your machine.
2. Download the GitHub repository to your local system.

## Documentation

### Data
To be honest, having accurate data is really important. If you mess with the data, it can make the predictions completely wrong. Here’s the data I used:
```python
# ([Hours_Studied, Hours_Slept], Result) (0 = Fail, 1 = Pass)
Data = [
    ([1, 2], 0),
    ([2, 3], 0),
    ([3, 5], 0),
    ([4, 5], 0),
    ([5, 6], 1),
    ([6, 5], 1),
    ([7, 8], 1),
    ([8, 8], 1),
    ([9, 7], 1)   
]
```

### Weights
---
Weights are values that adjust based on the input data and the labels. They try to find the best values that allow the model to make accurate predictions. During training, the weights are updated to minimize errors between the predicted and actual outcomes.

### Bias
---
Bias is used to prevent the model from always predicting 0 when the inputs are 0. Without bias, if all inputs are 0, the output would always be 0, regardless of the label. Adding a bias value allows the model to make more accurate predictions by shifting the output even when the inputs are zero.

### Sigmoid (Activation Function)
---
The **Sigmoid** activation function is used for classification tasks. It transforms the predicted output into a value between **0 and 1**, which is useful for binary classification (e.g., predicting "Pass" or "Fail"). The function squashes the output, making it easier to interpret as a probability.

**Formula:** 
$$\text{Sigmoid}(z) = \frac{1}{1 + e^{-z}}$$

Where:
* $\\z$ is the weighted sum of inputs plus bias.
* $\\e$ is Euler's number (approximately 2.718).

This formula ensures that the output of the sigmoid function always lies between 0 and 1, making it suitable for predicting probabilities in binary classification problems.

### Binary Cross Entropy (Loss Function)
---
Binary Cross Entropy (BCE) measures the distance between the predicted probability and the actual binary label (0 or 1). It is commonly used in binary classification problems to evaluate how well the predicted probabilities match the true labels.

**Formula:**
$$\text{BCE} = -\frac{1}{n} \sum_{i=1}^{n} \left[ Y_i \log(P_i) + (1 - Y_i) \log(1 - P_i) \right]$$

Where:
- $\\n$ is the number of data points (samples).
- $\\Y_i$ is the true label for the **i**-th sample (0 or 1).
- $\\P_i$ is the predicted probability of the positive class for the **i**-th sample.
- $\\log$ is the natural logarithm.

### Gradient Descent (Logistic Regression)
---
Gradient Descent is the optimization algorithm used to train the logistic regression model by adjusting the weights and bias to minimize the loss.

At each iteration:
- The model makes a prediction using the **sigmoid function**.
- The **Binary Cross-Entropy (BCE)** loss is computed to measure how far the prediction is from the actual label.
- **Partial derivatives** (gradients) are computed using the **chain rule**, because the BCE loss is nested inside the sigmoid function.
- Weights and bias are updated to gradually reduce the error (loss).

> 🤔 I had to understand why **partial derivatives** are used instead of total derivatives, and how the **chain rule** helps in breaking down the gradient of the composite function (BCE nested within sigmoid). Still i didn't understood the complete Math.

![Model Diagram](Model.png)

### User Input
Now that we have updated weights and bias after training, we can enter our own inputs to see how the model performs. Although it's not the most advanced model, it still works reasonably well for basic predictions.
