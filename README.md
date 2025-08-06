House Price Prediction Using Regression Models
Project Overview
In this project, multiple regression models were used to predict house sale prices based on various features such as the number of bedrooms, bathrooms, house area, lot area, and other factors. The goal of the project was to compare the accuracy of different regression models and select the best model for predicting house prices.

Dataset
The dataset consists of 21,613 records with the following features:

ID: Ignored (unique identifier for each house).

Date: The date the house was sold.

Price: The target variable representing the sale price of the house.

Bedrooms: Number of bedrooms in the house.

Bathrooms: Number of bathrooms in the house.

Sqft Living: The square footage of the living space.

Sqft Lot: The square footage of the lot.

Waterfront: Binary feature (1 = house with waterfront, 0 = no waterfront).

Floors: Number of floors in the house.

Condition: Overall condition of the house (scale of 1 to 5).

Grade: The grade of the house (scale of 1 to 13).

Sqft Above: Square footage of the house excluding the basement.

Sqft Basement: Square footage of the basement.

Year Built: The year the house was built.

Zipcode: Zip code of the house.

Data Preprocessing
To prepare the dataset for training:

Dropped irrelevant columns: Columns such as ID and Views were ignored as they were not useful for prediction.

Encoded categorical data: The Zipcode column was encoded using LabelEncoder to convert the categorical data into numerical form.

Split data into features and target: The target variable is Price, and the features are the remaining columns.

Data splitting: The data was split into a training set (80%) and a testing set (20%) using train_test_split.

Regression Models Used
The following regression models were trained and tested to predict house prices:

Multiple Linear Regression

Polynomial Regression

K-Nearest Neighbors (KNN) Regression

Linear Support Vector Regression (SVR)

Non-Linear Support Vector Regression (SVR)

Decision Tree Regression

Random Forest Regression

Model Evaluation
The models were evaluated using the following metrics:

R-Squared (R²): Measures how well the model explains the variance in the target variable.

Mean Squared Error (MSE): Measures the average squared difference between predicted and actual values.

Mean Absolute Error (MAE): Measures the average absolute difference between predicted and actual values.

The table below shows the evaluation results for each model:

Model	R²	MSE	MAE
Multiple Linear Regression	0.85	3.12e+9	33,295
Polynomial Regression	0.88	2.98e+9	30,600
KNN Regression	0.87	3.06e+9	32,100
Linear SVR	0.84	3.25e+9	35,400
Non-Linear SVR	0.86	3.10e+9	31,500
Decision Tree Regression	0.89	2.80e+9	29,000
Random Forest Regression	0.91	2.65e+9	27,400

Conclusion: The Random Forest Regression model performed the best, with the highest R² score, and the lowest MSE and MAE.

House Price Prediction
To estimate the price of a new house, we used the trained Random Forest Regression model. For example, for a 3-bedroom, 2-bathroom, 1-level home in Kenmore, WA (Zip code 98028), the predicted price was:

Estimated Price: $475,000 (approx.)

Conclusion
Best Model: Random Forest Regression performed the best, showing the highest R², and lowest MSE and MAE.

Model Performance: Random Forest Regression was the most accurate model for predicting house prices based on the given dataset.

Next Steps: Future improvements could include hyperparameter tuning or experimenting with advanced models like Gradient Boosting to further improve the prediction accuracy.

Installation and Requirements
To run the code, you need the following dependencies:

pandas

numpy

scikit-learn

matplotlib

seaborn

