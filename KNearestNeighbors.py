# CPSC 483 Project - K-Nearest Neighbors (KNN)
# Lexie Riley

# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error,
                             r2_score)

# for data import on colab
# testing_csv = "https://github.com/dharaapanchall/cpsc-483-project/blob/main/project/data_processed/test.csv?raw=true"
# testing = pd.read_csv(testing_csv, encoding='utf-8')

# train_csv = "https://github.com/dharaapanchall/cpsc-483-project/blob/main/project/data_processed/train.csv?raw=true"
# training = pd.read_csv(train_csv, encoding='utf-8')

# turn csv files into pandas DataFrames
training = pd.read_csv("project/data_processed/train.csv")
testing = pd.read_csv("project/data_processed/test.csv")

# separate out the target variable
X_train = training.drop(columns=["billing_position"])
y_train = training["billing_position"]

X_test = testing.drop(columns=["billing_position"])
y_test = testing["billing_position"]

# begin knn process
knn = KNeighborsRegressor(n_neighbors=5,
                          weights="distance",
                          metric="euclidean")

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

# check model performance
meanError = mean_absolute_error(y_test, y_pred)
meanSquareError = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(meanSquareError)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error: ", meanError)
print("Mean Squared Error: ", meanSquareError)
print("RMSE", rmse)
print("R-Squared", r2)
print()

# compare actual positions with predicted positions
knn_results = pd.DataFrame({
  "Billing Position": y_test.values,
  "Predicted Billing Position": y_pred
})
# print(knn_results.head(15))
# print()

# # visualize initial results
# plt.figure(figsize=(8,6))
# plt.scatter(y_test, y_pred, alpha=0.5)
# plt.plot([1,15], [1,15])
# plt.xlabel("Actual Billing Position")
# plt.ylabel("Predicted Billing Position")
# plt.title("KNN: Actual vs. Predicted Billing Position")
# plt.xlim(1,15)
# plt.ylim(1,15)
# plt.show()
# print()

# # visualize where errors are
# errors = y_test - y_pred
# plt.figure(figsize=(8,6))
# sns.histplot(errors,bins=15, kde=True)
# plt.xlabel("Prediction Error")
# plt.ylabel("Frequency")
# plt.title("KNN Prediction Error Distribution")
# plt.show()
# print()

# attempt to find best k values
# 3&5 for small size, 7&9 for medium size, 11&15 for large
knn_values = [3,5,7,9,11,15]
knn_tests = []

knn_values = [3,5,7,9,11,15]
knn_tests = []

fig1, axes1 = plt.subplots(2, 3, figsize=(18,10))
fig2, axes2 = plt.subplots(2, 3, figsize=(18,10))

axes1 = axes1.flatten()
axes2 = axes2.flatten()

for i, kVal in enumerate(knn_values):
  knn_model = KNeighborsRegressor(n_neighbors=kVal,
                          weights="distance",
                          metric="euclidean")
  knn_model.fit(X_train, y_train)

  y_prediction = knn_model.predict(X_test)

  # check performance for different k-values
  kVal_meanError = mean_absolute_error(y_test, y_prediction)
  kVal_meanSquareError = mean_squared_error(y_test, y_prediction)
  kVal_rmse = np.sqrt(kVal_meanSquareError)
  kVal_r2 = r2_score(y_test, y_prediction)

  # visualize initial results
  plt.figure(figsize=(8,6))
  plt.scatter(y_test, y_prediction, alpha=0.5)
  plt.plot([1,15], [1,15])
  plt.xlabel("Actual Billing Position")
  plt.ylabel("Predicted Billing Position")
  plt.suptitle("KNN: Actual vs. Predicted Billing Position")
  plt.title(f"For K-Value = {kVal}")
  plt.xlim(1,15)
  plt.ylim(1,15)
  plt.show()
  print()

  # visualize where errors are
  errors = y_test - y_prediction
  plt.figure(figsize=(8,6))
  sns.histplot(errors,bins=15, kde=True)
  plt.xlabel("Prediction Error")
  plt.ylabel("Frequency")
  plt.suptitle("KNN Prediction Error Distribution")
  plt.title(f"For K-Value = {kVal}")
  plt.show()
  print()

  knn_tests.append({
      "K-Value": kVal,
      "MAE": kVal_meanError,
      "MSE": kVal_meanSquareError,
      "RMSE": kVal_rmse,
      "R2": kVal_r2
  })

  # Actual vs Predicted graph
  ax1 = axes1[i]

  ax1.scatter(y_test, y_prediction, alpha=0.5)
  ax1.plot([1,15], [1,15], 'r--')
  ax1.set_xlabel("Actual Billing Position")
  ax1.set_ylabel("Predicted Billing Position")
  # ax1.set_suptitle("KNN: Actual vs. Predicted Billing Position")
  ax1.set_title(f"For K-Value = {kVal}")
  ax1.set_xlim(1,15)
  ax1.set_ylim(1,15)

  # visualize where errors are
  ax2 = axes2[i]

  errors = y_test - y_prediction
  
  sns.histplot(errors,bins=15, kde=True, ax=ax2)

  ax2.set_xlabel("Prediction Error")
  ax2.set_ylabel("Frequency")
  # plt.set_suptitle("KNN Prediction Error Distribution")
  ax2.set_title(f"For K-Value = {kVal}")
  # plt.show()
  # print()


fig1.suptitle("KNN: Actual vs. Predicted Billing Position", fontsize=16)
fig1.tight_layout(rect=[0,0,1,0.95])

fig2.suptitle("KNN Prediction Error Distribution", fontsize=16)
fig2.tight_layout(rect=[0,0,1,0.95])

plt.show()

knn_test_results = pd.DataFrame(knn_tests)
print(knn_test_results.head(15))
print()
