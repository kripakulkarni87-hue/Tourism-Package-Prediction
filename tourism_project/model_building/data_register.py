
from pathlib import Path
import pandas as pd

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "tourism.csv"

# Define expected columns from the project data dictionary
EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
    "PitchSatisfactionScore",
    "ProductPitched",
    "NumberOfFollowups",
    "DurationOfPitch"
]

def register_dataset():

    # Check whether the dataset exists
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Validate expected columns
    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    unexpected_columns = [
        col for col in df.columns
        if col not in EXPECTED_COLUMNS
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    if "ProdTaken" not in df.columns:
        raise ValueError("Target column ProdTaken is missing.")

    # Print registration summary
    print("DATASET REGISTRATION SUCCESSFUL")
    print("-" * 50)

    print(f"Dataset path: {DATA_PATH}")
    print(f"Number of records: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nExpected columns: All present")

    print("\nUnexpected columns:")
    print(unexpected_columns if unexpected_columns else "None")

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTarget variable distribution:")
    print(df["ProdTaken"].value_counts(dropna=False))

    print("\nDataset registration validation completed.")


if __name__ == "__main__":
    register_dataset()
