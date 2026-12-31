"""
Test file for the preprocessing
"""

import pandas as pd
from sklearn.compose import ColumnTransformer

from ml.preprocessing import create_preprocessor


def test_create_preprocessor():
    """
    Test for making sure the correct Object was created
    """

    preprocessor = create_preprocessor()

    assert isinstance(preprocessor, ColumnTransformer)


def test_preprocessor_transforms_data():
    """
    Test for making sure the transformed data has the correct shape
    """

    preprocessor = create_preprocessor()

    data = pd.DataFrame(
        {
            "Age": [22, None, 35],
            "SibSp": [1, 0, 0],
            "Parch": [0, 0, 0],
            "Fare": [7.25, 10.5, None],
            "Pclass": [3, 2, 1],
            "Sex": ["male", "female", "male"],
            "Embarked": ["S", "C", None],
        }
    )

    transformed_data = preprocessor.fit_transform(data)

    assert transformed_data.shape[0] == 3
    assert transformed_data.shape[1] > 0
