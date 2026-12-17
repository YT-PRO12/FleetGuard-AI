"""Boolean labels must not silently pass an integer binary target contract."""
import unittest
import pandas as pd

from train_model import validate_training_data


class BooleanTargetRejectionTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({
            "Type": ["L", "M"],
            "Air temperature [K]": [300.0, 301.0],
            "Process temperature [K]": [310.0, 311.0],
            "Rotational speed [rpm]": [1500, 1550],
            "Torque [Nm]": [40.0, 42.0],
            "Tool wear [min]": [20, 30],
            "Machine failure": [0, 1],
        })

    def test_true_false_targets_are_not_accepted_as_numeric_classes(self):
        frame = self.sample()
        frame["Machine failure"] = [False, True]
        with self.assertRaisesRegex(ValueError, "binary classes"):
            validate_training_data(frame)

    def test_mixed_boolean_and_integer_targets_are_rejected(self):
        frame = self.sample()
        frame["Machine failure"] = pd.Series([False, 1], dtype=object)
        with self.assertRaisesRegex(ValueError, "binary classes"):
            validate_training_data(frame)

if __name__ == "__main__":
    unittest.main()