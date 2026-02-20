# Housing Market Trends Analysis

This project analyzes housing market data to identify trends and factors affecting house sale prices.

## Dataset

The dataset `data/Transformed_Housing_Data2.csv` contains information about houses including sale prices, features like number of bedrooms/bathrooms, area, grade, condition, location, etc. It has been pre-transformed with dummy variables for categorical features.

## Analysis

The Jupyter notebook `Housing_Market_Analysis.ipynb` performs:

- Data loading and cleaning
- Exploratory data analysis (EDA)
- Data visualization
- Linear regression modeling to predict sale prices

## Requirements

Install dependencies: `pip install -r requirements.txt`

## Usage

Run the notebook: `jupyter notebook Housing_Market_Analysis.ipynb`

## Key Findings

- Dataset contains 21,609 house records with 31 features.
- Linear regression model achieves:
  - Mean Squared Error: 9,953,546,811.37
  - R-squared: 0.8440 (84.4% of variance in sale prices explained by the model)