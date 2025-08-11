#Standard imports
import numpy as np
import copy
import matplotlib.pyplot as plt
#Custom imports
from load_data import load_data
from helpers import sigmoid

train_x_orig, train_y, test_x_orig, test_y, classes = load_data()

#Flatten the test and train set
def flatten_test_and_train_set(train_x, test_x):
    train_x_flatten = train_x.reshape(train_x.shape[0], -1).T
    test_x_flatten = test_x.reshape(test_x.shape[0], -1).T
    return train_x_flatten, test_x_flatten # (12288, 209) (12288, 50)

#Initialize parameters
def initialize_with_zeros(dim):
    w = np.zeros((dim, 1))
    b = 0
    return w, b

#Forward propagation
def propagate(w, b, X, Y):
    m = X.shape[1]
    A = sigmoid(np.dot(w.T, X) + b)
    cost = -1/m * np.sum(Y * np.log(A) + (1-Y) * np.log(1-A))
    dw = 1/m * np.dot(X, (A-Y).T)
    db = 1/m * np.sum(A-Y)

    grads = {"dw": dw, "db": db}

    return grads, cost

#Optimization
def optimize(w, b, X, Y, num_iterations=1000, learning_rate=0.009, print_cost=False):
    """
    This function optimizes the parameters of the model using gradient descent
    """
    w = copy.deepcopy(w)
    b = copy.deepcopy(b)
    costs = []

    for i in range(num_iterations):
        grads, cost = propagate(w, b, X, Y)
        dw = grads["dw"]
        db = grads["db"]
        w = w - learning_rate * dw
        b = b - learning_rate * db
        if i % 100 == 0:
            costs.append(cost)
            if print_cost:
                print(f"Cost after iteration {i}: {cost}")
    params = {"w": w, "b": b}
    grads = {"dw": dw, "db": db}
    return params, grads, costs

#Predict
def predict(w, b, X):
    m = X.shape[1]
    Y_prediction = np.zeros((1, m))
    w = w.reshape(X.shape[0], 1)
    A = sigmoid(np.dot(w.T, X) + b)
    for i in range(A.shape[1]):
        if A[0, i] > 0.5:
            Y_prediction[0, i] = 1
        else:
            Y_prediction[0, i] = 0
    return Y_prediction

#Model
def model(X_train, Y_train, X_test, Y_test, num_iterations=2000, learning_rate=0.5, print_cost=False):
    w, b = initialize_with_zeros(X_train.shape[0])
    parameters, grads, costs = optimize(w, b, X_train, Y_train, num_iterations, learning_rate, print_cost)
    w = parameters["w"]
    b = parameters["b"]
    Y_prediction_test = predict(w, b, X_test)
    Y_prediction_train = predict(w, b, X_train)
    print("train accuracy: {} %".format(100 - np.mean(np.abs(Y_prediction_train - Y_train)) * 100))
    print("test accuracy: {} %".format(100 - np.mean(np.abs(Y_prediction_test - Y_test)) * 100))
    accuracy = 100 - np.mean(np.abs(Y_prediction_test - Y_test)) * 100
    d = {"costs": costs,
         "num_iterations": num_iterations,
         "w": w,
         "b": b,
         "Y_prediction_test": Y_prediction_test,
         "Y_prediction_train": Y_prediction_train,
         "accuracy": accuracy}
    return d

#Main
def main():
    train_x_flatten, test_x_flatten = flatten_test_and_train_set(train_x_orig, test_x_orig)

    logistic_regression_model = model(train_x_flatten, train_y, test_x_flatten, test_y, num_iterations=2000, learning_rate=0.5, print_cost=True)

    # Example of a picture that was wrongly classified.
    index = 1
    print ("y = " + str(test_y[0,index]) + ", you predicted that it is a \"" + classes[int(logistic_regression_model['Y_prediction_test'][0,index])].decode("utf-8") +  "\" picture.")
        
 


if __name__ == "__main__":
    main()