import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def load_data():
    """Loads the California Housing dataset."""
    print("Loading California Housing dataset...")
    try:
        housing = fetch_california_housing()
        df = pd.DataFrame(housing.data, columns=housing.feature_names)
        df['Target'] = housing.target
    except Exception as e:
        print(f"fetch_california_housing failed: {e}")
        print("Generating synthetic data...")
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=1000, n_features=8, noise=0.1, random_state=42)
        columns = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
        df = pd.DataFrame(X, columns=columns)
        df['Target'] = y
    return df

def preprocess_data(df):
    """Preprocesses the data: scaling and splitting."""
    X = df.drop('Target', axis=1)
    y = df['Target']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test

def train_model(X_train, y_train):
    """Trains a Linear Regression model."""
    print("Training model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluates the model and prints metrics."""
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nMean Squared Error: {mse:.4f}")
    print(f"R-squared: {r2:.4f}")
    
    return y_pred

def plot_results(y_test, y_pred):
    """Plots actual vs predicted values."""
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted House Prices')
    plt.savefig('prediction_plot.png')
    print("Prediction plot saved as 'prediction_plot.png'")
    # plt.show()

def main():
    # Load data
    df = load_data()
    print(f"Data shape: {df.shape}")
    print(df.head())
    
    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Evaluate model
    y_pred = evaluate_model(model, X_test, y_test)
    
    # Plot results
    plot_results(y_test, y_pred)
    
    print("\nDone!")

if __name__ == "__main__":
    main()
