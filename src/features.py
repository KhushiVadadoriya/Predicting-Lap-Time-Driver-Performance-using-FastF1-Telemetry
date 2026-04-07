import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["is_pit_out_lap"] = df["PitOutTime"].notna().astype(int)

    # remove pit laps + FIX warning
    df = df.loc[df["is_pit_out_lap"] == 0].copy()

    # safe assignment using .loc
    df.loc[:, "Compound"] = df["Compound"].astype("category").cat.codes
    df.loc[:, "Driver"] = df["Driver"].astype("category").cat.codes

    df = df.rename(columns={
        "Driver": "driver",
        "LapNumber": "lap_number",
        "Compound": "tire_compound",
        "Stint": "stint_number"
    })

    df["tire_age"] = df.groupby(["driver", "stint_number"]).cumcount()

    df = df[[
        "driver",
        "lap_number",
        "tire_compound",
        "stint_number",
        "tire_age",
        "LapTimeSeconds"
    ]]

    return df.dropna()