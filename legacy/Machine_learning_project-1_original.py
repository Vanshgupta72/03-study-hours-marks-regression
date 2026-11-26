import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,root_mean_squared_error
import matplotlib.pyplot  as plt 

data = pd.read_csv("Book1.csv")
X = data[["HOURS"]]
y = data["MARKS"]
model = LinearRegression()
model.fit(X,y)
predicted_Score = model.predict(X)
mae = mean_squared_error(y,predicted_Score)
mse = mean_squared_error(y,predicted_Score)
rmse = np.sqrt(mse)
print("Mean absloute error: ",mae)
print("Mean squarred error: ",mse)
print("Root mean squarred error: ",rmse)
hours = int(input("Enter no hours you studied: "))
ans = model.predict([[hours]])
print("Your predicted marks are: ",ans)






