import pytest
from pydantic import ValidationError

from api.server import PassengerBase


def test_valid_passenger():
    passenger = PassengerBase(
        Age=25, Sex="male", Pclass=3, SibSp=0, Parch=0, Fare=7.25, Embarked="S"
    )

    assert passenger.Age == 25
    assert passenger.Sex == "male"


def test_invalid_sex():
    with pytest.raises(ValidationError):
        PassengerBase(
            Age=25, Sex="unknown", Pclass=3, SibSp=0, Parch=0, Fare=7.25, Embarked="S"
        )
