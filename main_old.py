import pandas as pd 
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load the dataset
housing = pd.read_csv("housing.csv.csv")

# 2. Create a stratified test set
housing["income_cat"] = pd.cut(housing["median_income"],
                                 bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                 labels=[1, 2, 3, 4, 5])
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.iloc[train_index].drop("income_cat", axis=1)# We will work on the copy of the training data
    strat_test_set = housing.iloc[test_index].drop("income_cat", axis=1) # seet aside the test set for later use

    # we will work on the copy of the training data
housing = strat_train_set.copy()

# 3. Seprate features and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

# print(housing, housing_labels)

# 4. List the Separate numerical and categorical columns
num_attribs = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5. let's create pipelines for numerical clumns and categorical columns

# For numerical columns, we will use median imputation and standard scaling. For categorical columns, we will use one-hot encoding.
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Construct a full pipeline 
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs)
])

# 6. transform the data using the full pipeline
housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared.shape)

# 7. Train a model

#liniar regression model
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
from sklearn.metrics import mean_squared_error
import numpy as np

lin_rmse = np.sqrt(mean_squared_error(housing_labels, lin_preds))
print(lin_rmse)
#print(f"The root mean squared error of the linear regression model is: {lin_rmse}")
lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_labels, scoring="neg_mean_squared_error")
print(pd.Series(lin_rmses).describe())

#Decision tree model
tree_reg = DecisionTreeRegressor()
tree_reg.fit(housing_prepared, housing_labels)
tree_preds = tree_reg.predict(housing_prepared)
from sklearn.metrics import mean_squared_error
import numpy as np

tree_rmse = np.sqrt(mean_squared_error(housing_labels, tree_preds))
print(tree_rmse)
tree_rmses = -cross_val_score(tree_reg, housing_prepared, housing_labels, scoring="neg_mean_squared_error")
#print(f"The root mean squared error of the decision tree model is: {tree_rmse}")
print(pd.Series(tree_rmses).describe())

# Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

random_forest_reg = RandomForestRegressor()
random_forest_reg.fit(housing_prepared, housing_labels)

random_forest_preds = random_forest_reg.predict(housing_prepared)

random_forest_rmse = np.sqrt(
    mean_squared_error(housing_labels, random_forest_preds)
)
random_forest_rmses = -cross_val_score(random_forest_reg, housing_prepared, housing_labels, scoring="neg_mean_squared_error")
print(random_forest_rmse)
#print(f"The root mean squared error of the random forest model is: {random_forest_rmse}")
print(pd.Series(random_forest_rmses).describe())    
