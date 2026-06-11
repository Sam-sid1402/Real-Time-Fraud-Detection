import numpy as np
import pandas as pd

FEATURES = ["amt",
"amount_vs_customer_avg",
"customer_avg_previous_amount",
"is_night",
"is_first_transaction",
"hour",
"customer_age_years",
"merchant_freq",
"job_freq",
"gender",
"time_since_last_transaction_sec",
"category",
"distance_customer_merchant_km",
]

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate distance between two points on Earth in kilometers.
    
    Parameters:
        lat1, lon1: customer coordinates
        lat2, lon2: merchant coordinates
        
    Returns:
        Distance in kilometers (NumPy array / Pandas Series)
    """
    
    R = 6371.0  # Earth's radius in km

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c

def customer_transactions(df) -> pd.DataFrame:
    df = df.sort_values(["cc_num", "trans_date_trans_time"])

    df["customer_previous_total_amount"] = (
        df.groupby("cc_num")["amt"]
        .transform(lambda x: x.cumsum().shift(1))
    )

    df["customer_previous_transaction_count"] = (
        df.groupby("cc_num")
        .cumcount()
    )

    df["time_since_last_transaction_sec"] = (
        df.groupby("cc_num")["trans_date_trans_time"]
        .diff()
        .dt.total_seconds()
    )

    df["is_first_transaction"] = (
        df["customer_previous_transaction_count"] == 0
    )

    df["customer_avg_previous_amount"] = (
        df["customer_previous_total_amount"] /
        df["customer_previous_transaction_count"]
    )

    train_median_amount = df["amt"].median()

    df["customer_avg_previous_amount"] = (
        df["customer_avg_previous_amount"]
        .fillna(train_median_amount)
    )

    df["time_since_last_transaction_sec"] = (
        df["time_since_last_transaction_sec"]
        .fillna(-1)
    )

    df["amount_vs_customer_avg"] = (
        df["amt"] / df["customer_avg_previous_amount"]
    )

    return df


def feature_engineering(df) -> pd.DataFrame:
    merchant_freq = df['merchant'].value_counts(normalize=True)
    df['merchant_freq'] = df['merchant'].map(merchant_freq)

    job_freq = df['job'].value_counts(normalize=True)
    df['job_freq'] = df['job'].map(job_freq)


    df['gender'] = df['gender'].map({
        "M" : 0,
        "F" : 1,
    })


    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time']) 
    df['month'] = df['trans_date_trans_time'].dt.month
    df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'] >= 5
    df['hour'] = df['trans_date_trans_time'].dt.hour
    df['is_night'] = (df['hour'] >= 22) | (df['hour'] <= 5)

    df['dob'] = pd.to_datetime(df['dob']) 
    df['customer_age_years'] = (df['trans_date_trans_time'] - df['dob']).dt.days /365.25


    df["distance_customer_merchant_km"] = haversine_distance(
        df["lat"],
        df["long"],
        df["merch_lat"],
        df["merch_long"]
    )


    df = customer_transactions(df)
    
    df = df[FEATURES]

    

    return df

