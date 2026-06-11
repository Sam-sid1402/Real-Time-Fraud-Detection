import pandas as pd


THRESHOLD = 0.65


def get_action(fraud_prob) -> dict:
    risk_score = round(fraud_prob * 100)

    if fraud_prob < 0.30:
        risk_level = "low"
        action = "approve"
    elif fraud_prob < THRESHOLD:
        risk_level = "medium"
        action = "manual_review"
    else:
        risk_level = "high"
        action = "block_or_review"

    return {
        "fraud_probability": round(float(fraud_prob), 4),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "action": action,
    }


def add_decision_columns(df, fraud_probabilities) -> pd.DataFrame:
    df = df.copy()

    df["fraud_probability"] = fraud_probabilities
    df["prediction"] = (
        df["fraud_probability"] >= THRESHOLD
    ).astype(int)

    decision_results = df["fraud_probability"].apply(get_action)

    df["risk_score"] = decision_results.apply(lambda x: x["risk_score"])
    df["risk_level"] = decision_results.apply(lambda x: x["risk_level"])
    df["action"] = decision_results.apply(lambda x: x["action"])

    return df


def predict_with_decision_engine(raw_df,X,pipeline,) -> pd.DataFrame:
    raw_df_aligned = raw_df.loc[X.index].copy()

    fraud_probabilities = pd.Series(
        pipeline.predict_proba(X)[:, 1],
        index=X.index,
        name="fraud_probability"
    )

    result_df = add_decision_columns(
        raw_df_aligned,
        fraud_probabilities
    )


    return result_df