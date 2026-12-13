"""Training-frame validation prevents silent feature and label drift."""
import unittest
import pandas as pd

from train_model import FEATURES, TARGET, validate_training_data


def fixture():
    return pd.DataFrame({
        "Type": ["L", "H"],
        "Air temperature [K]": [300.0, 301.0],
        "Process temperature [K]": [310.0, 311.0],
        "Rotational speed [rpm]": [1500, 1600],
        "Torque [Nm]": [40.0, 42.0],
        "Tool wear [min]": [10, 20],
        "Machine failure": [0, 1],
        "UDI": [101, 102],
    })


class TrainingDataContractTests(unittest.TestCase):
    def test_returns_only_declared_features_and_target_without_mutating_input(self):
        source = fixture()
        result = validate_training_data(source)
        self.assertEqual(list(result.columns), [*FEATURES, TARGET])
        self.assertNotIn("UDI", result.columns)
        self.assertIn("UDI", source.columns)
        self.assertEqual(len(result), 2)

    def test_rejects_missing_nonfinite_and_invalid_target_values(self):
        cases = []
        missing = fixture().drop(columns=["Torque [Nm]"])
        cases.append(missing)
        nonfinite = fixture()
        nonfinite.loc[0, "Air temperature [K]"] = float("inf")
        cases.append(nonfinite)
        invalid_target = fixture()
        invalid_target.loc[0, TARGET] = 2
        cases.append(invalid_target)
        single_class = fixture()
        single_class[TARGET] = 0
        cases.append(single_class)
        for frame in cases:
            with self.subTest(columns=list(frame.columns)):
                with self.assertRaises(ValueError):
                    validate_training_data(frame)


if __name__ == "__main__":
    unittest.main()
