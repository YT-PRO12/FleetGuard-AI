"""Contract tests for training-data selection and validation."""
import pandas as pd
import pytest
from train_model import FEATURES, TARGET, validate_training_data

def frame():
    return pd.DataFrame({
        "Type":["L","M"], "Air temperature [K]":[300.0,301.0],
        "Process temperature [K]":[310.0,311.0], "Rotational speed [rpm]":[1500,1550],
        "Torque [Nm]":[40.0,42.0], "Tool wear [min]":[20,30],
        "Machine failure":[0,1], "UDI":[1,2], "Product ID":["A","B"], "TWF":[0,1]
    })

def test_keeps_only_declared_model_fields_without_mutating_source():
    original=frame(); result=validate_training_data(original)
    assert list(result.columns)==[*FEATURES,TARGET]
    assert "UDI" not in result and "Product ID" not in result and "TWF" not in result
    pd.testing.assert_frame_equal(original,frame())

@pytest.mark.parametrize("mutate,match",[
    (lambda data:data.drop(columns=["Torque [Nm]"]),"Missing training columns"),
    (lambda data:data.assign(**{"Tool wear [min]":float("inf")}),"finite numbers"),
    (lambda data:data.assign(**{"Air temperature [K]":float("nan")}),"missing values"),
    (lambda data:data.assign(**{"Machine failure":[0,2]}),"binary classes"),
    (lambda data:data.assign(Type=["L"," "]),"non-empty strings"),
])
def test_rejects_invalid_training_tables(mutate,match):
    with pytest.raises(ValueError,match=match): validate_training_data(mutate(frame()))

def test_rejects_non_dataframe_and_empty_frame():
    with pytest.raises(TypeError): validate_training_data([])
    with pytest.raises(ValueError,match="at least one row"): validate_training_data(frame().iloc[:0])