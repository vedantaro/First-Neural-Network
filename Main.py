import math
import random

# 🧠 Training Data: [Hours_Studied, Hours_Slept] -> Result (0 = Fail, 1 = Pass)
Data = [
[(1, 1), 0],
[(1, 5), 0],
[(5, 1), 0],
[(5, 5), 1],
[(2, 2), 0],
[(2, 4), 0],
[(4, 2), 0],
[(4, 4), 1],
[(3, 3), 1],
[(3, 2), 0],
[(2, 3), 0],
[(3, 5), 1],
[(5, 3), 1],
[(1, 3), 0],
[(3, 1), 0],
[(6, 6), 1]
]



# 🏋️ Weights
# These determine how important each input (study hours, sleep hours) is in making the prediction.
# The model will adjust these values during training to get better predictions.
W1 = random.uniform(-1, 1)  # weight for study hours
W2 = random.uniform(-1, 1)  # weight for sleep hours

# ⚙️ Bias
# Bias is used because:
# Without it, if both inputs are 0, the output will always be 0 (fail).
# For example:
#   Without bias: Z = 0*W1 + 0*W2 = 0
#   With bias:    Z = 0*W1 + 0*W2 + B = B (can be non-zero)
# So bias allows the model to give a non-zero prediction even with zero inputs.
B = random.uniform(-1, 1)

# 🔁 Sigmoid Activation Function
# Formula: 1/(1 + e^z) e = 2.71828 (Euler's Number)
# The sigmoid squashes the output between 0 and 1, making it useful for binary prediction.
# If z is very positive, sigmoid(z) is close to 1 (pass).
# If z is very negative, sigmoid(z) is close to 0 (fail).
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# Binary Cross Entropy 
# Formula: BCE= − 1/N  ∑ [Y * log(P) + (1 - Y) * (1 - log(P)] Y = Actual Label Value , P = Predicted Value, N = Number Of Data
# Measures how far the predicted probability P is from the true label Y 
# Using Natural Log
def Binary_Cross_Entropy(Y, P):
    epsilon = 1e-15    
    P = max(min(P, 1 - epsilon), epsilon)  # Clip P to ensure it's not exactly 0 or 1
    # Y is actual label (0 or 1), P is predicted probability (between 0 and 1)
    return - (Y*math.log(P) + (1 - Y) *  math.log(1 - P))


# Gradient Descent function to train the model by updating weights and bias
def Gradient_Descent(Data, Epochs =10000, LR=0.02):
    global W1, W2, B

    for Epoch in range(Epochs):
        Total_Loss = 0
        for Inputs, Label in Data:
            Study, Sleep = Inputs[0], Inputs[1]

            # 1. Prediction:
            # ŷ = sigmoid(z) where z = W1*x1 + W2*x2 + B
            # sigmoid(z) = 1 / (1 + e^(-z)) converts output to probability (0 to 1).
            Z = Study*W1 + Sleep*W2 + B # Calculate weighted sum + bias (Z)
            Prediction = sigmoid(Z) # Pass through sigmoid to get prediction probability

            # 2. Loss (Binary Cross Entropy):
            # J = -[y * log(ŷ) + (1 - y) * log(1 - ŷ)]
            # Measures how far prediction is from actual label y.
            Loss = Binary_Cross_Entropy(Label, Prediction)
            Total_Loss += Loss

            # 3. Gradient (Partial Derivatives using Chain Rule):
            # ∂J/∂Wi = (ŷ - y) * xi (error * input feature)
            # ∂J/∂B = (ŷ - y) (error)

            # 4. Update Rules:
            # Wi := Wi - learning_rate * ∂J/∂Wi
            # B  := B  - learning_rate * ∂J/∂B

            W1 = W1 - LR * (Prediction - Label) * Study
            W2 = W2 - LR * (Prediction - Label) * Sleep
            B = B - LR * (Prediction - Label)
            
        # Average loss for this epoch (iteration)
        Total_Loss = Total_Loss / len(Data) 
        
        #if (Epoch % 100 == 0):
        #    print(f"Iteration {Epoch}, Loss: {Total_Loss}")

    
def Predict():
    Study = int(input('Enter Number Of Study Hours: '))
    Sleep = int(input('Enter Number Of Sleep Hours: '))

    if not (0 <= Study <= 6) or not (0 <= Sleep <= 6):
        return "Please enter values between 0 and 6."
    else:
        Z = Study*W1 + Sleep*W2 + B 
        Prediction = sigmoid(Z)
        return 'Pass' if Prediction >=0.7 else 'Fail'

if __name__ == '__main__':
    Gradient_Descent(Data) # Get Accurates Weights And Bias
    print(Predict())
        
