"""
Preprocessing  
This file contains the preprocessing part/steps for the case study.  
Pipeline - https://www.geeksforgeeks.org/machine-learning/what-is-exactly-sklearnpipelinepipeline/  
SimpleImputer - Replaces missing values using e.g. mean, median  
ColumnTransformer -   
OneHotEncoder - Encodes categorical features, in this case Sex, Embarked, Pclass  
"""
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_preprocessor(scale_numeric=False):
    """
    Creates a preprocessor pipeline/columntransformer
    
    Parameters:
    -----------
    scale_numeric: True/False whether numerical features should be scaled
                    Default is False
    """
    #Array containing the column names of the numerical features
    numerical_features = [
        "Age",
        "SibSp",
        "Parch",
        "Fare"
    ]

    #Array containing the column names of the categorical features
    categorical_features = [
        "Pclass",
        "Sex",
        "Embarked"
    ]

    #Pipeline for preprocessing numerical features
    #Missing values are filled in with the median value
    if(scale_numeric):
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
    else:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

    #Pipeline for preprocessing categorical features
    #Missing values are filled in with the most frequent value
    #And the values are OneHotEncoded
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    #Finally the two pipelines are merged/put together
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])
    
    return preprocessor