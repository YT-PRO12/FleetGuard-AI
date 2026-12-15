"""Contract tests for training-data selection and validation."""
import unittest
import pandas as pd
from train_model import FEATURES, TARGET, validate_training_data

def frame():
    return pd.DataFrame({
        "Type": ["L", "M"],
        "Air temperature [K]": [300.0, 301.0],
        "Process temperature [K]": [310.0, 311.0],
        "Rotational speed [rpm]": [1500, 1550],
        "Torque [Nm]": [40.0, 42.0],
        "Tool wear [min]": [20, 30],
        "Machine failure": [0, 1],
        "UDI": [1, 2],
        "Product ID": ["A", "B"],
        "TWF": [0, 1],
    })

class TrainingDataBoundaryTests(unittest.TestCase):
    def test_only_declared_model_fields_are_selected_without_mutation(self):
        original = frame()
        result = validate_training_data(original)
        self.assertEqual(list(result.columns), [*FEATURES, TARGET])
        self.assertNotIn("UDI", result.columns)
        self.assertNotIn("Product ID", result.columns)
        self.assertNotIn("TWF", result.columns)
        pd.testing.assert_frame_equal(original, frame())

    def test_missing_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing training columns"):
            validate_training_data(frame().drop(columns=["Torque [Nm]"]))

    def test_nonfinite_and_missing_features_are_rejected(self):
        nonfinite = frame()
        nonfinite.loc[0, "Tool wear [min]"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite numbers"):
            validate_training_data(nonfinite)
        missing = frame()
        missing.loc[0, "Air temperature [K]"] = float("nan")
        with self.assertRaisesRegex(ValueError, "missing values"):
            validate_training_data(missing)

    def test_invalid_target_category_and_empty_frame_are_rejected(self):
        target = frame()
        target["Machine failure"] = [0, 2]
        with self.assertRaisesRegex(ValueError, "binary classes"):
            validate_training_data(target)
        category = frame()
        category.loc[1, "Type"] = " "
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            validate_training_data(category)
        with self.assertRaisesRegex(ValueError, "at least one row"):
            validate_training_data(frame().iloc[:0])

if __name__ == "__main__":
    unittest.main()