import fastf1
import pandas as pd


def load_race_data(year: int, gp: str, session_type: str = "R") -> pd.DataFrame:
    fastf1.Cache.enable_cache('data/')

    session = fastf1.get_session(year, gp, session_type)
    session.load()

    laps = session.laps

    df = laps[[
        "Driver",
        "LapTime",
        "LapNumber",
        "Compound",
        "Stint",
        "PitOutTime"
    ]].copy()

    df = df.dropna(subset=["LapTime"])

    df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()

    return df