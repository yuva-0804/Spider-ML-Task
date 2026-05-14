import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


housing = fetch_california_housing()

x = housing.data
y = housing.target

table = pd.DataFrame(x, columns=housing.feature_names)
table["price"] = y
print(table.head())

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

scale = StandardScaler()
x_train = scale.fit_transform(x_train)
x_test = scale.transform(x_test)

x_train = np.c_[np.ones(x_train.shape[0]), x_train]
x_test = np.c_[np.ones(x_test.shape[0]), x_test]


def ridge(x, y, lr=0.01, steps=1000, lam=0.1):
    rows, cols = x.shape

    w = np.zeros(cols)
    loss_list = []

    for i in range(steps):
        pred = x @ w
        diff = pred - y

        loss = (1 / rows) * np.sum(diff ** 2) + lam * np.sum(w[1:] ** 2)
        loss_list.append(loss)

        grad = (2 / rows) * (x.T @ diff)
        grad[1:] = grad[1:] + 2 * lam * w[1:]

        w = w - lr * grad

    return w, loss_list


def lasso(x, y, lr=0.01, steps=1000, lam=0.1):
    rows, cols = x.shape

    w = np.zeros(cols)
    loss_list = []

    for i in range(steps):
        pred = x @ w
        diff = pred - y

        loss = (1 / rows) * np.sum(diff ** 2) + lam * np.sum(abs(w[1:]))
        loss_list.append(loss)

        grad = (2 / rows) * (x.T @ diff)
        grad[1:] = grad[1:] + lam * np.sign(w[1:])

        w = w - lr * grad

    return w, loss_list


ridge_w, ridge_loss = ridge(x_train, y_train)
lasso_w, lasso_loss = lasso(x_train, y_train)

ridge_output = x_test @ ridge_w
lasso_output = x_test @ lasso_w


def find_mse(actual, predicted):
    return np.mean((actual - predicted) ** 2)


print("\nRidge Regression")
print("Mean Squared Error:", find_mse(y_test, ridge_output))

print("\nLasso Regression")
print("Mean Squared Error:", find_mse(y_test, lasso_output))


plt.figure(figsize=(10, 5))
plt.plot(ridge_loss, label="Ridge")
plt.plot(lasso_loss, label="Lasso")

plt.xlabel("Number of iterations")
plt.ylabel("Loss value")
plt.title("Loss vs Iterations")
plt.legend()
plt.grid(True)
plt.show()


print("\nRidge weights:")
print(ridge_w)

print("\nLasso weights:")
print(lasso_w)