"""Confirm boolean-looking NumPy scalars are rejected without rejecting floats."""
import unittest
import numpy as np
import pandas as pd

from train_model import validate_training_data


class NumpyBooleanTargetTests(unittest.TestCase):
    def base_frame(self):
        return pd.DataFrame({
            "Type": ["L", "M"],
            "Air temperature [K]": [300.0, 301.0],
            "Process temperature [K]": [310.0, 311.0],
            "Rotational speed [rpm]": [1500, 1550],
            "Torque [Nm]": [40.0, 42.0],
            "Tool wear [min]": [20, 30],
            "Machine failure": [0, 1],
        })

    def test_object_numpy_boolean_target_is_rejected(self):
        frame = self.base_frame()
        frame["Machine failure"] = pd.Series([np.bool_(False), np.bool_(True)], dtype=object)
        with self.assertRaisesRegex(ValueError, "binary classes"):
            validate_training_data(frame)

    def test_numeric_float_binary_labels_remain_valid(self):
        frame = self.base_frame()
        frame["Machine failure"] = [0.0, 1.0]
        result = validate_training_data(frame)
        self.assertEqual(result["Machine failure"].tolist(), [0.0, 1.0])

if __name__ == "__main__":
    unittest.main()