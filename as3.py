# PART I

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("AWCustomers.csv")
df["BirthDate"] = pd.to_datetime(df["BirthDate"], errors="coerce")
df["Age"] = (pd.Timestamp.today() - df["BirthDate"]).dt.days // 365

selected_columns = [
    "Gender",
    "Age",
    "MaritalStatus",
    "NumberCarsOwned",
    "NumberChildrenAtHome",
    "TotalChildren",
    "Education",
    "Occupation",
    "YearlyIncome",
    "HomeOwnerFlag",
    "CountryRegionName"
]

df = df[selected_columns]

# PART II

num_cols = [
    "Age",
    "YearlyIncome",
    "NumberCarsOwned",
    "NumberChildrenAtHome",
    "TotalChildren"
]

cat_cols = [
    "Gender",
    "MaritalStatus",
    "Education",
    "Occupation",
    "HomeOwnerFlag",
    "CountryRegionName"
]

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

df["Age_Binned"] = pd.cut(df["Age"], bins=5, labels=False)
df["Income_Binned"] = pd.cut(df["YearlyIncome"], bins=5, labels=False)

minmax_scaler = MinMaxScaler()
df[num_cols] = minmax_scaler.fit_transform(df[num_cols])


std_scaler = StandardScaler()
df[num_cols] = std_scaler.fit_transform(df[num_cols])

df[["Age_Binned", "Income_Binned"]] = std_scaler.fit_transform(
    df[["Age_Binned", "Income_Binned"]]
)


df = pd.get_dummies(
    df,
    columns=["Gender", "MaritalStatus", "Education", "Occupation", "CountryRegionName"],
    drop_first=False
)


# PART III

obj1 = df.iloc[0].values
obj2 = df.iloc[1].values


smc = np.sum(obj1 == obj2) / len(obj1)


x_bin = (obj1 > 0).astype(int)
y_bin = (obj2 > 0).astype(int)

intersection = np.sum((x_bin == 1) & (y_bin == 1))
union = np.sum((x_bin == 1) | (y_bin == 1))
jaccard = intersection / union if union != 0 else 0


cos_sim = cosine_similarity([obj1], [obj2])[0][0]

correlation = df["Age"].corr(df["YearlyIncome"])

print("Simple Matching Coefficient:", smc)
print("Jaccard Similarity:", jaccard)
print("Cosine Similarity:", cos_sim)
print("Correlation (Age vs YearlyIncome):", correlation)

df.to_csv("AWCustomers_transformed.csv", index=False)