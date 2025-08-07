import pandas as pd
import matplotlib.pyplot as mt
import sklearn.neighbors as knn
mydata = pd.read_csv("data_height.csv")

X= mydata[ ["height"] ]
y= mydata[ ["weight"] ]
model = knn.KNeighborsRegressor(n_neighbors=3)
model.fit(X, y)
print(model.predict([[160]]))
