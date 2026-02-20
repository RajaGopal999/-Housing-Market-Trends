import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv('data/Transformed_Housing_Data2.csv')

print("Data loaded successfully. Shape:", df.shape)

# Prepare data for modeling
X = df.drop('Sale_Price', axis=1)
y = df['Sale_Price']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Model Evaluation:')
print(f'Mean Squared Error: {mse:.2f}')
print(f'R-squared: {r2:.4f}')