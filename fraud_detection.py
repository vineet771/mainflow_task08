# # fraud_detection_main.py

# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.preprocessing import LabelEncoder
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# # 1. Load Dataset
# df = pd.read_csv("fraud_detection.csv")

# # 2. Preprocessing
# print("Missing values:\n", df.isnull().sum())

# # Encode categorical 'Type' column
# le = LabelEncoder()
# df['Type'] = le.fit_transform(df['Type'])

# # 3. Feature Engineering
# df['Amount_per_1000'] = df['Amount'] / 1000
# df['Log_Amount'] = df['Amount'].apply(lambda x: np.log(x + 1))

# # 4. Split data into features and target
# X = df.drop(['Transaction ID', 'Is Fraud'], axis=1)
# y = df['Is Fraud']

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# # 5. Hyperparameter Tuning using GridSearchCV
# param_grid = {
#     'criterion': ['gini', 'entropy'],
#     'max_depth': [3, 5, 10, None],
#     'min_samples_split': [2, 5, 10]
# }

# grid = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=5, scoring='f1')
# grid.fit(X_train, y_train)

# print("Best Parameters:", grid.best_params_)
# best_model = grid.best_estimator_

# # 6. Model Evaluation
# y_pred = best_model.predict(X_test)

# print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
# print("\nClassification Report:\n", classification_report(y_test, y_pred))
# print("Accuracy Score:", accuracy_score(y_test, y_pred))


# fraud_detection_main.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Load Dataset
df = pd.read_csv("fraud_detection.csv")

# 2. Preprocessing
print("Missing values:\n", df.isnull().sum())

# Encode categorical 'Type' column
le = LabelEncoder()
df['Type'] = le.fit_transform(df['Type'])

# 3. Feature Engineering
df['Amount_per_1000'] = df['Amount'] / 1000
df['Log_Amount'] = df['Amount'].apply(lambda x: np.log(x + 1))

# 4. Split data into features and target
X = df.drop(['Transaction ID', 'Is Fraud'], axis=1)
y = df['Is Fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 5. Hyperparameter Tuning using GridSearchCV with StratifiedKFold
param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}

# Use StratifiedKFold with 2 splits (to avoid class imbalance issue)
cv = StratifiedKFold(n_splits=2)
grid = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=cv, scoring='f1')
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
best_model = grid.best_estimator_

# 6. Model Evaluation
y_pred = best_model.predict(X_test)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))
