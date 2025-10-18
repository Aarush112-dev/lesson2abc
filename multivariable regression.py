import pandas as pd
import numpy as np

data = pd.read_csv("Lesson 2 - Multi Variable Regression\BostonHousing.csv")
data = data.drop(columns=["chas","ptratio","b"])
print(data.info())
x = data.drop(columns=["medv"]) #combines x1,x2,x3... by removing unwanted column
y = data["medv"]

#training and testing sets
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=5) #0.2 = chooses random 20% of data for testing
#random state is used to ensure the split is reproducable every time the code is run, commonly used integers are 1,5,42,100

from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(x_train, y_train)
y_pred = lr.predict(x_test)

#predict whether model is performing well
from sklearn.metrics import mean_squared_error #metrix for checking accuracy of model to help understand error value between model and test
#MSE= 1/n i=1∑n (yi −y^ i )2

mse = mean_squared_error(y_test,y_pred)
print(mse)
print(np.sqrt(mse)) #root mean squared error

#polynomial regression
from sklearn.preprocessing import PolynomialFeatures

features = PolynomialFeatures(degree=2) #makes model, degree fixes power of x
x_trainpoly = features.fit_transform(x_train)
x_testpoly = features.fit_transform(x_test)
lr.fit(x_trainpoly, y_train)
y_pred = lr.predict(x_testpoly)

mse = mean_squared_error(y_test,y_pred)
print(mse)
print(np.sqrt(mse)) 



