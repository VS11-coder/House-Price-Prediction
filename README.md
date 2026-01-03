# House Price Prediction

This project implements a Linear Regression model to predict house prices using the California Housing dataset.

## Dataset
The dataset used is the California Housing dataset, which contains information about housing in California districts.
Features include:
- MedInc: Median income in block group
- HouseAge: Median house age in block group
- AveRooms: Average number of rooms per household
- AveBedrms: Average number of bedrooms per household
- Population: Block group population
- AveOccup: Average number of household members
- Latitude: Block group latitude
- Longitude: Block group longitude

Target: Median house value for California districts.

## Requirements
Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage
Run the main script:

```bash
python main.py
```

The script will:
1. Load the dataset.
2. Preprocess the data (scaling, splitting).
3. Train a Linear Regression model.
4. Evaluate the model (MSE, R-squared).
5. Save a plot of Actual vs Predicted prices to `prediction_plot.png`.

## Results
The model achieves an R-squared score of approximately 0.58 on the test set, which is typical for a simple Linear Regression on this dataset.
