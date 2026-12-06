import pandas as pd
import numpy as np

d1 = {'Social_media_followers':[1000000, np.nan, 2000000, 1310000, 1700000, np.nan, 4100000, 1600000, 2200000, 1000000],
'Sold_out':[1,0,0,1,0,0,0,1,0,1]}
df1=pd.DataFrame(data=d1)
print(df1)
X1=df1[['Social_media_followers']]
y1=df1['Sold_out']
from sklearn.model_selection import train_test_split
X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.3, random_state=42)
print(X1_train.shape)
print(X1_test.shape)
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression()
from sklearn.pipeline import make_pipeline
pipe1 = make_pipeline(imputer, lr)
print(pipe1.fit(X1_train, y1_train))
print(pipe1.score(X1_test, y1_test))
print(pipe1.score(X1_train,y1_train))
print(pipe1.named_steps['simpleimputer'].statistics_)
print(pipe1.named_steps['logisticregression'].coef_)
#first make pipeline done now we will use more advanced pipeline

d2 = {'Genre':['Rock', 'Metal', 'Bluegrass', 'Rock', np.nan, 'Rock', 'Rock', np.nan, 'Bluegrass', 'Rock'],
    'Social_media_followers':[1000000, np.nan, 2000000, 1310000, 1700000, np.nan, 4100000, 1600000, 2200000, 1000000],
    'Sold_out':[1,0,0,1,0,0,0,1,0,1]}
df2=pd.DataFrame(data=d2)
print(df2)
X=df2.iloc[:,0:2]
y=df2.iloc[:,2]  
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(X_train.shape)
num_cols = ['Social_media_followers']
cat_cols = ['Genre']    
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])
from sklearn.preprocessing import OneHotEncoder
cat_pipeline = Pipeline(steps=[ 
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore',sparse_output=False))
])
from sklearn.compose import ColumnTransformer
col_transformer = ColumnTransformer(transformers=[
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
],
remainder='drop',
n_jobs=-1)
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier()
pipefinal = make_pipeline(col_transformer, dt)
print(pipefinal.fit(X_train, y_train))
print(pipefinal.score(X_test, y_test))