from sklearn.tree import DecisionTreeRegressor
import pandas as pd

file_path = 'melb_data.csv'
melb_data = pd.read_csv(file_path)

melb_data=melb_data.dropna(axis=0)

y=melb_data.Price

features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
melb_features = melb_data[features]

melb_model = DecisionTreeRegressor(random_state=42)
melb_model.fit(melb_features,y)

from sklearn.metrics import mean_absolute_error
predicted_home_prices = melb_model.predict(melb_features)
mean_absolute_error(y, predicted_home_prices)