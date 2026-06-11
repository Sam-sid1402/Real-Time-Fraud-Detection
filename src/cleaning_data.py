import pandas as pd



def cleaning_data(df)-> pd.DataFrame:
    df.drop_duplicates(subset="trans_num",inplace=True)
    df.dropna(inplace=True)
    df.drop(columns=["first","last","city","street","city_pop","Unnamed: 0"],inplace=True)

    return df