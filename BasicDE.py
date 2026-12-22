import pandas as pd

path = "melb_data.csv"

print("Path to dataset files:", path)

melbourne_data=pd.read_csv(path)

#print a summary of the data 
melbourne_data.describe()
print(melbourne_data.describe())


