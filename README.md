# Travel Package Purchase Prediction

A machine learning classification project that analyzes customer and travel-related information to predict whether a customer is likely to purchase a travel package. The project covers data cleaning, exploratory data analysis, feature engineering, preprocessing, model comparison, hyperparameter tuning, and ROC curve evaluation.

# Project Overview
Travel companies can use customer information to better understand customer preferences and identify potential buyers. This project uses the Travel.csv dataset and the ProdTaken target column to build a binary classification model. The target indicates whether a customer took/purchased the offered product or travel package (1) or did not (0).

The workflow prepares the dataset for machine learning by handling missing values, standardizing inconsistent categories, creating a customer-visit feature, encoding categorical variables, and scaling numerical variables. Several classification algorithms are evaluated, and RandomizedSearchCV is used to search for improved Random Forest hyperparameters.

# Objectives
- Explore customer, contact, travel, and package-related data.
- Identify and handle missing values and inconsistent category labels.
- Create useful features for model development.
- Convert categorical data into numeric form and scale numerical features.
- Train and compare classification algorithms.
- Tune a Random Forest model using randomized cross-validation.
- Evaluate model performance using classification metrics and an ROC curve.
  
# Technologies and Libraries
- Python – programming language
- Pandas – data loading and manipulation
- NumPy – numerical operations
- Matplotlib – plotting and ROC curve visualization
- Seaborn / Plotly Express – visualization libraries imported for exploratory analysis
- Scikit-learn – preprocessing, model training, hyperparameter tuning, and evaluation
- Warnings – control warning output
- Jupyter Notebook – interactive development environment
- 
# Dataset

The project reads a CSV file named Travel.csv. The notebook uses customer and travel-related fields such as:
- Gender, MaritalStatus, and TypeofContact
- Age, DurationOfPitch, and NumberOfFollowups
- PreferredPropertyStar, NumberOfTrips, and MonthlyIncome
- NumberOfPersonVisiting and NumberOfChildrenVisiting
- ProdTaken – the target variable
The exact columns available depend on the version of Travel.csv used. Keep the dataset file in the same directory as the notebook, or update the file path in the code.

# Project Workflow

1. Data Loading and Initial Inspection
- Load Travel.csv into a Pandas DataFrame.
- Preview records with head().
- Check missing values with isnull().sum().
- Examine category distributions using value_counts().
2. Data Cleaning
The notebook standardizes inconsistent category values:
- Replaces Fe Male with Female in Gender.
- Replaces Single with Unmarried in MaritalStatus.
Missing values are imputed using the median for selected numerical columns and the mode for selected categorical or discrete columns:
- Median: Age, DurationOfPitch, NumberOfTrips, and MonthlyIncome.
- Mode: TypeofContact, NumberOfFollowups, PreferredPropertyStar, and NumberOfChildrenVisiting.
The identifier column CustomerID is removed because it is not used as a predictive feature.
3. Feature Engineering
A new feature named TotalVisiting is created by adding NumberOfPersonVisiting and NumberOfChildrenVisiting. The two original columns are then dropped to avoid retaining the separate counts alongside the combined feature.
4. Feature Identification and Target Separation
Numerical and categorical columns are identified. Numerical columns are further examined as discrete or continuous features. The target column is separated from the input features:
- X: all predictor columns except ProdTaken
- y: ProdTaken
The data is split into training and testing sets using an 80:20 ratio and random_state=42.
5. Data Preprocessing
A Scikit-learn ColumnTransformer applies two transformations:
- OneHotEncoder(drop='first') to categorical columns.
- StandardScaler to numerical columns.
The preprocessor is fitted on the training data and is intended to transform both the training and test data consistently.
6. Model Training and Comparison
The notebook compares these classification algorithms:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
For training and test data, it calculates:
- Accuracy
- Weighted F1-score
- Precision
- Recall
- ROC-AUC score
These metrics provide a broader view of model performance than accuracy alone.
7. Hyperparameter Tuning
RandomizedSearchCV with cross-validation is used to search for Random Forest hyperparameters, including maximum depth, maximum features, minimum samples required to split a node, and number of estimators. The best parameter combination is then used to train a tuned Random Forest model.
8. ROC Curve
The notebook generates a Receiver Operating Characteristic (ROC) curve using the tuned Random Forest model's predicted probabilities and saves the plot as auc.png. The curve visualizes the trade-off between the true-positive rate and false-positive rate across classification thresholds.

# Installation

1. Clone or download this repository.
2. Place Travel.csv in the project directory.
3. Install the required packages:
pip install pandas numpy matplotlib seaborn plotly scikit-learn jupyter
4. Start Jupyter Notebook:
jupyter notebook
5. Open the project notebook and run the cells in order.

# Important Implementation Note
In the shared code, X_train is transformed with preprocessor.fit_transform(X_train), but X_test is passed to model prediction in its original, untransformed form. Apply the same fitted preprocessor to the test set before training and evaluation:
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)
This ensures that the training and test data have the same encoded and scaled feature representation. Fit the preprocessor only on the training set to avoid data leakage.

Also, use the actual roc_auc_score or roc_curve result from the evaluated model rather than manually entering a fixed AUC value in the ROC-plot configuration. Depending on the installed Scikit-learn version, replace the max_features="auto" search option with a supported value such as "sqrt", "log2", or None if it is rejected.
Output
When executed successfully, the notebook prints training and test evaluation metrics for the selected classifiers and tuned Random Forest model. It also displays the ROC curve and saves it to auc.png. The exact metric values depend on the dataset and environment; no fixed accuracy is claimed in this README.

# Future Enhancements

- Build a reusable Scikit-learn Pipeline combining preprocessing and model training.
- Compare additional models such as Support Vector Machine, K-Nearest Neighbors, and XGBoost.
- Add feature-importance analysis and explain the strongest purchase predictors.
- Use stratified train-test splitting and threshold tuning where appropriate.
- Save the trained model and preprocessing pipeline for reuse.
- Develop a Streamlit or Flask interface for customer-level predictions.

# Learning Outcomes
This project provides practical experience in data preprocessing, missing-value imputation, categorical encoding, feature scaling, feature engineering, binary classification, model evaluation, hyperparameter optimization, and ROC curve interpretation.

# Author
Aniruddh Chougule
