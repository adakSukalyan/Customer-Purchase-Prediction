import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

data = pd.read_csv("customer_purchase_prediction_dataset.csv")
data = data.drop("Name", axis=1)

le = LabelEncoder()

data["Gender"] = le.fit_transform(data["Gender"])
data["Purchased_Product"] = le.fit_transform(data["Purchased_Product"])
data["City"] = le.fit_transform(data["City"])

print(data.head(20))

X = data[["Age", "Gender", "City", "Monthly_Salary", "Spending_Score"]].values.astype(float)
y = data["Purchased_Product"].values.astype(float)

X = X / np.max(X, axis=0)
y = y / np.max(y)

def leakyrelu(h):
    if h >= 0:
        return h
    else:
        return 0.01 * h

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# 3 Hidden Neurons
w1 = [0.1] * 5
w2 = [0.2] * 5
w3 = [0.13] * 5

b1 = 0.2
b2 = 0.18
b3 = 0.15
b4 = 0.2

v1 = 0.1
v2 = 0.2
v3 = 0.3

eta = 0.001
epoch = 40

for e in range(epoch):

    mse = 0

    for i in range(len(X_train)):

        h1 = b1
        h2 = b2
        h3 = b3

        for j in range(len(X_train[i])):

            h1 += w1[j] * X_train[i][j]
            h2 += w2[j] * X_train[i][j]
            h3 += w3[j] * X_train[i][j]

        a1 = leakyrelu(h1)
        a2 = leakyrelu(h2)
        a3 = leakyrelu(h3)

        out = v1 * a1 + v2 * a2 + v3 * a3 + b4

        error = y_train[i] - out

        mse += error ** 2

        delta_0 = error

        if h1 > 0:
            d1 = 1
        else:
            d1 = 0.01

        if h2 > 0:
            d2 = 1
        else:
            d2 = 0.01

        if h3 > 0:
            d3 = 1
        else:
            d3 = 0.01

        delta_h1 = delta_0 * v1 * d1
        delta_h2 = delta_0 * v2 * d2
        delta_h3 = delta_0 * v3 * d3

        v1 = v1 + eta * delta_0 * a1
        v2 = v2 + eta * delta_0 * a2
        v3 = v3 + eta * delta_0 * a3

        for j in range(5):

            w1[j] = w1[j] + eta * delta_h1 * X_train[i][j]
            w2[j] = w2[j] + eta * delta_h2 * X_train[i][j]
            w3[j] = w3[j] + eta * delta_h3 * X_train[i][j]

        b1 = b1 + eta * delta_h1
        b2 = b2 + eta * delta_h2
        b3 = b3 + eta * delta_h3
        b4 = b4 + eta * delta_0

    mse = mse / len(X_train)

    print("Epoch:", e + 1, "MSE:", mse)

print("Final MSE:", mse)

# Testing

pred = []

for i in range(len(X_test)):

    h1 = b1
    h2 = b2
    h3 = b3

    for j in range(len(X_test[i])):

        h1 += w1[j] * X_test[i][j]
        h2 += w2[j] * X_test[i][j]
        h3 += w3[j] * X_test[i][j]

    a1 = leakyrelu(h1)
    a2 = leakyrelu(h2)
    a3 = leakyrelu(h3)

    out = v1 * a1 + v2 * a2 + v3 * a3 + b4

    if out >= 0.5:
        pred.append(1)
    else:
        pred.append(0)

print("Predicted:", pred)
print("Actual:", y_test)

correct = 0

for i in range(len(y_test)):

    if pred[i] == y_test[i]:
        correct += 1
accuracy = correct / len(y_test)
print("Accuracy:", accuracy)

# Final MSE: 0.08866720445800354
# Predicted: [0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
# Actual: [0. 0. 0. 1. 1. 1. 0. 0. 1. 0. 1. 0. 0. 0. 1. 0. 1. 1. 0. 0. 1. 0. 0. 0.
#  1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 1. 1. 0. 0. 0. 0. 0. 1. 0. 1.
#  0. 1. 0. 0. 0. 1. 0. 1. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 1. 0. 1. 1.
#  1. 1. 1. 0. 0. 0. 1. 1. 1. 0. 0. 0. 1. 0. 0. 1. 1. 0. 0. 1. 0. 0. 0. 0.
#  1. 0. 1. 1.]
# Accuracy: 0.88