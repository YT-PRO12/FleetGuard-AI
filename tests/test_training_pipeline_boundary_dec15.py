"""End-to-end preprocessing checks without fitting on held-out rows."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train_model import FEATURES, TARGET, build_pipeline

def dataset():
    return pd.DataFrame({
        "Type":["L","M","H","L","M","H"],
        "Air temperature [K]":[298,299,300,301,302,303],
        "Process temperature [K]":[308,309,310,311,312,313],
        "Rotational speed [rpm]":[1400,1450,1500,1550,1600,1650],
        "Torque [Nm]":[35,38,40,42,45,48],
        "Tool wear [min]":[10,20,30,40,50,60],
        "Machine failure":[0,0,0,1,1,1]
    })

def test_pipeline_fits_and_accepts_an_unseen_product_type():
    data=dataset(); model=build_pipeline(LogisticRegression(max_iter=200,class_weight="balanced",random_state=42))
    model.fit(data[FEATURES],data[TARGET])
    unseen=data[FEATURES].iloc[[0]].copy(); unseen.loc[:, "Type"]="X"
    probabilities=model.predict_proba(unseen)
    assert probabilities.shape==(1,2)
    assert abs(float(probabilities[0].sum())-1.0)<1e-12
    assert int(model.predict(unseen)[0]) in (0,1)

def test_pipeline_keeps_feature_schema_explicit():
    model=build_pipeline(LogisticRegression())
    assert [name for name,_,_ in model.steps[0][1].transformers]==["num","cat"]