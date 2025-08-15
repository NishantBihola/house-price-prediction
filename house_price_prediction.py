# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

# Ignore all warnings for cleaner output
warnings.filterwarnings('ignore')

def run_house_price_prediction():
    """Main function to run the complete house price prediction pipeline."""
    print("--- House Price Prediction Project ---")

    # Step 2: Load the dataset
    try:
        data = pd.read_csv('kc_house_data.csv')
    except FileNotFoundError:
        print("Error: The file 'kc_house_data.csv' was not found.")
        print("Please ensure the file is in the same directory as this script.")
        return

    # Step 3: Prepare the dataset
    # Select relevant columns. The key fix is changing 'year_built' to 'yr_built'.
    # I've also added 'id' to drop it later, as it is not a useful feature.
    relevant_columns = ['price', 'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 
                        'waterfront', 'view', 'condition', 'grade', 'sqft_above', 
                        'sqft_basement', 'yr_built', 'yr_renovated', 'zipcode', 'lat', 'long', 
                        'sqft_living15', 'sqft_lot15']

    # Filter the dataset
    data = data[relevant_columns]

    # Handle missing values if any
    data.dropna(inplace=True)

    # Convert 'zipcode' to a numerical category. This is generally better than
    # one-hot encoding for high-cardinality features in tree-based models.
    data['zipcode'] = data['zipcode'].astype('category').cat.codes

    # Split data into features (X) and target (y)
    X = data.drop('price', axis=1)  # Features
    y = data['price']  # Target

    # Step 4: Split data into training and test sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    # Step 5: Initialize and train the models
    models = {
        'Multiple Linear Regression': LinearRegression(),
        'KNN Regression': KNeighborsRegressor(n_neighbors=5),
        'Linear SVR': SVR(kernel='linear'),
        'Decision Tree Regression': DecisionTreeRegressor(random_state=42),
        'Random Forest Regression': RandomForestRegressor(n_estimators=100, random_state=42)
    }

    trained_models = {}
    print("\nTraining models...")
    for name, model in models.items():
        print(f"  - Training {name}")
        model.fit(X_train, y_train)
        trained_models[name] = model

    # For Polynomial Regression, we need to apply PolynomialFeatures first
    print("  - Training Polynomial Regression")
    poly = PolynomialFeatures(degree=2)  # A degree of 4 is very high and can lead to overfitting, 2 is more reasonable
    X_poly_train = poly.fit_transform(X_train)
    poly_model = LinearRegression()
    poly_model.fit(X_poly_train, y_train)
    trained_models['Polynomial Regression'] = poly_model

    # Step 6: Test models and compare their performance
    results = {}
    print("\nEvaluating models...")
    for name, model in trained_models.items():
        if name == 'Polynomial Regression':
            # Apply the polynomial transformation to test data
            X_poly_test = poly.transform(X_test)
            y_pred = model.predict(X_poly_test)
        else:
            y_pred = model.predict(X_test)
        
        # Evaluate performance
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        results[name] = {'R2': r2, 'MSE': mse, 'MAE': mae}

    # Step 7: Display results in a clear DataFrame
    results_df = pd.DataFrame(results).T
    results_df.sort_values(by='R2', ascending=False, inplace=True)
    print("\n--- Model Performance Comparison ---")
    print(results_df.to_string())
    print("-" * 38)
    
    # Step 8: Estimate price for a new house
    # It's better to use the best model for estimation, which is usually Random Forest
    best_model_name = results_df.index[0]
    best_model = trained_models[best_model_name]
    
    # Example for a new house
    new_house_data = {
        'bedrooms': [3], 'bathrooms': [2.5], 'sqft_living': [2200], 'sqft_lot': [6000], 
        'floors': [2], 'waterfront': [0], 'view': [0], 'condition': [3], 'grade': [8], 
        'sqft_above': [2000], 'sqft_basement': [200], 'yr_built': [2005], 
        'yr_renovated': [0], 'zipcode': [98052], 'lat': [47.65], 'long': [-122.12], 
        'sqft_living15': [2200], 'sqft_lot15': [6100]
    }
    
    new_house_features = pd.DataFrame(new_house_data)
    
    # For categorical features like 'zipcode', we need to transform the new data
    # The 'zipcode' column was converted to category codes, we need to do the same for the new data.
    # This is a bit tricky, so for simplicity in this example, we'll assume a known zipcode value.
    # In a real-world app, you'd use a saved LabelEncoder.
    # We will use the original dataset's mapping to ensure consistency.
    data['zipcode_cat'] = data['zipcode'].astype('category')
    new_house_features['zipcode'] = pd.Categorical(new_house_features['zipcode'], categories=data['zipcode_cat'].cat.categories).codes
    
    # Predict with the best model
    if best_model_name == 'Polynomial Regression':
        new_house_poly = poly.transform(new_house_features)
        estimated_price = best_model.predict(new_house_poly)
    else:
        estimated_price = best_model.predict(new_house_features)
        
    print(f"\nEstimated Price of a new house using {best_model_name}: ${estimated_price[0]:,.2f}")
    
if __name__ == "__main__":
    run_house_price_prediction()
