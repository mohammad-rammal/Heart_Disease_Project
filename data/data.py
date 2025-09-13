from ucimlrepo import fetch_ucirepo
import pandas as pd

# fetch dataset
heart_disease = fetch_ucirepo(id=45)

# data (as pandas dataframes)
X = heart_disease.data.features
y = heart_disease.data.targets

# combine features and target
df = pd.concat([X, y], axis=1)

# save to CSV
df.to_csv("heart_disease.csv", index=False)

# metadata
print(heart_disease.metadata)

# variable information
print(heart_disease.variables)
