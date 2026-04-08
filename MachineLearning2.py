import pandas as pd
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

df = sns.load_dataset("titanic")

encoder = OneHotEncoder(sparse_output=False)
encoded = encoder.fit_transform(df[['sex']])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(['sex']))

col_index = df.columns.get_loc('sex')
df = df.drop(columns=['sex'])
for i, column in enumerate(encoded_df.columns):
    df.insert(col_index + i, column, encoded_df[column])

##################################

missing_percent = df.isnull().mean() * 100
print("Missing Values Percentage:\n")
print(missing_percent)

###################################

imputer= SimpleImputer(strategy='mean')
df['age'] = imputer.fit_transform(df[['age']])

##################################
print(df.head())

