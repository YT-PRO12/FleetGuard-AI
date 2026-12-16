"""Reject ambiguous training schemas before fitting a classifier."""
import unittest

import pandas as pd

from train_model import validate_training_data


class TrainingSchemaEdgeTests(unittest.TestCase):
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

    def test_duplicate_column_names_are_rejected(self):
        frame = self.sample()
        frame.columns = ["Type", "Air temperature [K]", "Air temperature [K]",
                         "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
                         "Machine failure"]
        with self.assertRaisesRegex(ValueError, "duplicate column names"):
            validate_training_data(frame)

    def test_one_class_target_is_not_a_valid_comparison_dataset(self):
        frame = self.sample()
        frame["Machine failure"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "both binary classes"):
            validate_training_data(frame)

if __name__ == "__main__":
    unittest.main()