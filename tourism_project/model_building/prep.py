
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "tourism.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"

# Configuration
TARGET_COLUMN = "ProdTaken"
ID_COLUMN = "CustomerID"
TEST_SIZE = 0.20
RANDOM_STATE = 42

def prepare_data():

    # Load original dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Remove unnecessary saved index column, if present
    df.drop(columns=["Unnamed: 0"], errors="ignore", inplace=True)

    # Standardise categorical values
    df["Gender"] = df["Gender"].replace({
        "Fe Male": "Female"
    })

    df["MaritalStatus"] = df["MaritalStatus"].replace({
        "Unmarried": "Single"
    })

    # Separate input features and target
    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y = df[TARGET_COLUMN]

    # Perform stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Combine features and target for saving
    train_data = X_train.copy()
    train_data[TARGET_COLUMN] = y_train

    test_data = X_test.copy()
    test_data[TARGET_COLUMN] = y_test

    # Create processed data directory
    PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)

    # Save training and testing datasets
    train_data.to_csv(PROCESSED_DATA_PATH / "train.csv", index=False)
    test_data.to_csv(PROCESSED_DATA_PATH / "test.csv", index=False)

    # Display preparation summary
    print("DATA PREPARATION COMPLETED")
    print("-" * 45)
    print(f"Training dataset shape: {train_data.shape}")
    print(f"Testing dataset shape: {test_data.shape}")
    print(f"Training dataset saved: {PROCESSED_DATA_PATH / 'train.csv'}")
    print(f"Testing dataset saved: {PROCESSED_DATA_PATH / 'test.csv'}")

    print("\nTraining target distribution:")
    print(train_data[TARGET_COLUMN].value_counts(normalize=True).sort_index().mul(100).round(2))

    print("\nTesting target distribution:")
    print(test_data[TARGET_COLUMN].value_counts(normalize=True).sort_index().mul(100).round(2))

if __name__ == "__main__":
    prepare_data()
