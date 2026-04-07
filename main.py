from src.data_loader import load_race_data
from src.features import engineer_features
from src.train import train_model, get_feature_importance


def main():
    df = load_race_data(2023, "Bahrain")

    df = engineer_features(df)

    model, mae, r2, feature_names = train_model(df)

    importance_df = get_feature_importance(model, feature_names)

    print("\nModel Performance:")
    print(f"MAE: {mae:.2f} seconds")
    print(f"R2 Score: {r2:.2f}")

    print("\nFeature Importance:")
    print(importance_df)

    print("\nKey Insights:")

    top_features = importance_df.head(3)["feature"].tolist()

    print(
        f"Top predictors: {', '.join(top_features)}.\n"
        "This shows lap time is mainly influenced by tire degradation (tire_age), "
        "race progression (lap_number), and strategy (stint/tire compound)."
    )


if __name__ == "__main__":
    main()