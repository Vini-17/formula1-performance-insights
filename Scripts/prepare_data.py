import pandas as pd
from sklearn.model_selection import train_test_split

# ==============================
# CONFIG
# ==============================
CLASSIFICATION_SIZE = 1500
TRAIN_SIZE = 1000
TEST_SIZE = 500

# ==============================
# 1. Load Raw Datasets
# ==============================
results = pd.read_csv("data/raw/results.csv")
races = pd.read_csv("data/raw/races.csv")
constructors = pd.read_csv("data/raw/constructors.csv")
drivers = pd.read_csv("data/raw/drivers.csv")

# ==============================
# 2. Replace '\N' with NaN
# ==============================
for df_ in [results, races, constructors, drivers]:
    df_.replace("\\N", pd.NA, inplace=True)

# ==============================
# 3. Merge datasets
# ==============================
df = results.merge(
    races[["raceId", "year", "round", "circuitId"]],
    on="raceId",
    how="left"
)

df = df.merge(
    constructors[["constructorId"]],
    on="constructorId",
    how="left"
)

df = df.merge(
    drivers[["driverId", "dob"]],
    on="driverId",
    how="left"
)

# ==============================
# 4. Create target variable
# ==============================
df["positionOrder"] = pd.to_numeric(df["positionOrder"], errors="coerce")
df["podium_finish"] = (df["positionOrder"] <= 3).astype(int)

# ==============================
# 5. Time-aware sorting
# ==============================
df = df.sort_values(["driverId", "year", "round"])

# ==============================
# 6. Feature Engineering (DOMAIN ONLY)
# ==============================

# Driver age
df["dob"] = pd.to_datetime(df["dob"], errors="coerce")
df["driver_age"] = df["year"] - df["dob"].dt.year

# Driver experience
df["driver_experience"] = df.groupby("driverId").cumcount()

# Constructor experience
df = df.sort_values(["constructorId", "year", "round"])
df["constructor_experience"] = df.groupby("constructorId").cumcount()

# Rolling averages (last 5 races)
df = df.sort_values(["driverId", "year", "round"])

df["avg_grid_last_5"] = (
    df.groupby("driverId")["grid"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

df["avg_finish_last_5"] = (
    df.groupby("driverId")["positionOrder"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

# Binning rolling features
df["avg_grid_last_5_cat"] = pd.cut(
    df["avg_grid_last_5"],
    bins=[0, 5, 10, 25],
    labels=["front", "mid", "back"]
)

df["avg_finish_last_5_cat"] = pd.cut(
    df["avg_finish_last_5"],
    bins=[0, 5, 10, 25],
    labels=["strong", "average", "weak"]
)

# ==============================
# 7. Select EXACTLY 12 logical columns
# ==============================
final_df = df.loc[:, [
    "grid",
    "year",
    "round",
    "driver_age",
    "driver_experience",
    "constructor_experience",
    "constructorId",
    "circuitId",
    "avg_grid_last_5_cat",
    "avg_finish_last_5_cat",
    "podium_finish"
]]

# ==============================
# 8. Convert numeric columns & drop NaNs
# ==============================
numeric_cols = [
    "grid",
    "year",
    "round",
    "driver_age",
    "driver_experience",
    "constructor_experience"
]

final_df[numeric_cols] = final_df[numeric_cols].apply(
    pd.to_numeric, errors="coerce"
)

final_df = final_df.dropna()

# ==============================
# 9. Sample EXACTLY 1500 rows
# ==============================
final_df = final_df.sort_values(["year", "round"]).reset_index(drop=True)

# Chronological split: the most recent races become the test set, so no
# future information can reach the training set.
window = final_df.tail(TRAIN_SIZE + TEST_SIZE)
train_df_raw = window.head(TRAIN_SIZE)
test_df_raw = window.tail(TEST_SIZE)

classification_df = window.copy()

X_train = train_df_raw.drop("podium_finish", axis=1)
y_train = train_df_raw["podium_finish"]
X_test = test_df_raw.drop("podium_finish", axis=1)
y_test = test_df_raw["podium_finish"]

train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

# ==============================
# 11. Save outputs (ONLY 3 FILES)
# ==============================
classification_df.to_csv(
    "data/processed/f1_top10_classification.csv",
    index=False
)

train_df.to_csv(
    "data/processed/f1_train.csv",
    index=False
)

test_df.to_csv(
    "data/processed/f1_test.csv",
    index=False
)

# ==============================
# 12. Logs
# ==============================
print("prepare_data.py completed successfully")
print("Classification rows:", classification_df.shape[0])
print("Train rows:", train_df.shape[0])
print("Test rows:", test_df.shape[0])
