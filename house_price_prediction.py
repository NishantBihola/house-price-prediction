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

# Step 2: Load the dataset
data = pd.read_csv('kc_house_data.csv')  # Updated file path

# Step 3: Prepare the dataset
# Select relevant columns
relevant_columns = ['date', 'price', 'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'waterfront', 'floors', 'condition', 'grade', 
                    'sqft_above', 'sqft_basement', 'year_built', 'zipcode']

# Filter the dataset
data = data[relevant_columns]

# Encode the 'zipcode' column using LabelEncoder
le = LabelEncoder()
data['zipcode'] = le.fit_transform(data['zipcode'])

# Split data into features (X) and target (y)
X = data.drop('price', axis=1)  # Features
y = data['price']  # Target

# Split data into training and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Initialize and train the models
models = {
    'Multiple Linear Regression': LinearRegression(),
    'Polynomial Regression': PolynomialFeatures(degree=4),
    'KNN Regression': KNeighborsRegressor(n_neighbors=5),
    'Linear SVR': SVR(kernel='linear'),
    'Non-Linear SVR': SVR(kernel='rbf'),
    'Decision Tree Regression': DecisionTreeRegressor(random_state=42),
    'Random Forest Regression': RandomForestRegressor(n_estimators=100, random_state=42)
}

trained_models = {}
for name, model in models.items():
    if name == 'Polynomial Regression':
        # For Polynomial Regression, we need to apply PolynomialFeatures to the data first
        poly = PolynomialFeatures(degree=4)
        X_poly_train = poly.fit_transform(X_train)
        model = LinearRegression()  # Polynomial regression is applied with linear regression model
        model.fit(X_poly_train, y_train)
        trained_models[name] = model
    else:
        model.fit(X_train, y_train)
        trained_models[name] = model

# Step 5: Test models and compare their performance
results = {}
for name, model in trained_models.items():
    if name == 'Polynomial Regression':
        # Apply the polynomial transformation to test data
        X_poly_test = models['Polynomial Regression'].transform(X_test)
        y_pred = model.predict(X_poly_test)
    else:
        y_pred = model.predict(X_test)
    
    # Evaluate performance
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    results[name] = {'R2': r2, 'MSE': mse, 'MAE': mae}

# Step 6: Display results
results_df = pd.DataFrame(results).T
print(results_df)

# Step 7: Estimate price for a new house (e.g., a 3-bedroom, 2-bathroom house in Kenmore, WA)
new_house_features = pd.DataFrame({
    'bedrooms': [3],
    'bathrooms': [2],
    'sqft_living': [2000],  # Example value
    'sqft_lot': [5000],     # Example value
    'waterfront': [0],      # 0 for no waterfront
    'floors': [1],          # 1-level home
    'condition': [3],       # Condition (1-5)
    'grade': [7],           # Grade (1-13)
    'sqft_above': [1500],   # Example value
    'sqft_basement': [500], # Example value
    'year_built': [1995],   # Example value
    'zipcode': [le.transform([98028])[0]]  # Zipcode transformed
})

# Step 8: Estimate price with the best model (assuming Random Forest is the best model here)
estimated_price = trained_models['Random Forest Regression'].predict(new_house_features)
print(f"Estimated Price of the new house: ${estimated_price[0]:,.2f}")
