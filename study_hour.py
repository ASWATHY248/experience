import pandas as pd
import matplotlib.pyplot as mt
import sklearn.neighbors as knn
mydata = pd.read_csv("data.csv")

X= mydata[ ["STUDY HOURS"] ]
y= mydata[ ["EXAM SCORE"] ]
model = knn.KNeighborsRegressor(n_neighbors=3)
model.fit(X, y)
print(model.predict([[10]]))