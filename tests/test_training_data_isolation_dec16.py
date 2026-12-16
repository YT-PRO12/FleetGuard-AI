"""Training validation returns a clean independent feature table."""
import unittest
import pandas as pd
from train_model import FEATURES, TARGET, validate_training_data


class TrainingDataIsolationTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({
            "Type": ["L", "M"],
            "Air temperature [K]": [300.0, 301.0],
            "Process temperature [K]": [310.0, 311.0],
            "Rotational speed [rpm]": [1500, 1550],
            "Torque [Nm]": [40.0, 42.0],
            "Tool wear [min]": [20, 30],
            "Machine failure": [0, 1],
            "UDI": [1, 2],
        })

    def test_output_is_an_independent_ordered_copy(self):
        source = self.sample()
        original = source.copy(deep=True)
        selected = validate_training_data(source)
        self.assertEqual(list(selected.columns), [*FEATURES, TARGET])
        selected.loc[0, "Air temperature [K]"] = 999.0
        pd.testing.assert_frame_equal(source, original)
        self.assertEqual(selected.loc[0, "Air temperature [K]"], 999.0)

    def test_extra_metadata_columns_are_dropped_without_mutating_input(self):
        source = self.sample()
        source["operator_note"] = ["fixture-a", "fixture-b"]
        selected = validate_training_data(source)
        self.assertNotIn("operator_note", selected.columns)
        self.assertIn("operator_note", source.columns)

if __name__ == "__main__":
    unittest.main()