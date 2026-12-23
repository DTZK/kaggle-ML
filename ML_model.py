import pandas as pd

file_path = "melb_data.csv"

melb_data = pd.read_csv(file_path)

col_overview= melb_data.columns

print(col_overview)

#get rid of missing values
melb_data = melb_data.dropna(axis=0)

y=melb_data.Price

#Choosing Features
melb_features =['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
X=melb_data[melb_features]

print(X.describe())

print(X.head())

#Building Model
from sklearn.tree import DecisionTreeRegressor
#Define model
melb_model = DecisionTreeRegressor(random_state=42)
melb_model.fit(X,y)

print("Making predictions for the following 5 houses:")
print(X.head())
print("The predictions are")
print(melb_model.predict(X.head()))