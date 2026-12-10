import numpy as np
import pandas as pd

CAT_COLS= [
    "pickup",
    "delivery",
    "equipment",
    "route"
]

def build_city_map(data):
    pickup_loc= data[
        ["pickup","pickup_lat","pickup_lon"]
    ].rename(
        columns={
            "pickup":"city",
            "pickup_lat":"lat",
            "pickup_lon":"lon"
        }
        
    )

    delivery_locs=data[
        ["delivery","delivery_lat","delivery_lon"]

    ].rename(
        columns={
            "delivery":"city",
            "delivery_lat":"lat",
            "delivery_lon":"lon"
        }
        
    )

    locations= pd.concat(
        [pickup_loc,delivery_locs],
        ignore_index=True
    )

    city_map= (
        locations.dropna()
        .groupby("city")[["lat","lon"]]
        .first()
        .to_dict("index")
    )

    return city_map


def city_cords(data,city_map):

    df=data.copy()

    df["pickup_lat"]=df["pickup"].map(
        lambda city:city_map.get(city,{}).get("lat",np.nan)
    )
    df["pickup_lon"]=df["pickup"].map(
        lambda city:city_map.get(city,{}).get("lon",np.nan)
    )
    df["delivery_lat"]=df["delivery"].map(   
        lambda city:city_map.get(city,{}).get("lat",np.nan)
    )
    df["delivery_lon"]=df["delivery"].map(   
        lambda city:city_map.get(city,{}).get("lon",np.nan)
    )

    return df

def date_signal(*frames):
    pooled = pd.concat([f[["date", "quote_signal"]] for f in frames])
    return pooled.groupby("date")["quote_signal"].mean().rename("qs_date")

def geo_dist(lat1,lon1,lat2,lon2):

    lat1=np.radians(lat1)    
    lat2=np.radians(lat2)
    lon1=np.radians(lon1)
    lon2=np.radians(lon2)

    dlat=lat2-lat1
    dlon=lon2-lon1

    
    a= np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 3958.8*2*np.arcsin(np.sqrt(a))


def feature(data,medians=None,qs_by_date=None):   

    df=data.copy()    

    df["negative_weight"] = (
        df["weight"] < 0
    ).astype(int)

    df["weight"] = df["weight"].abs()  ## i assumed negative weight as signed error so i convert them to positive weights 
    
    df["date"]=pd.to_datetime(df["date"])

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear

    df["weekofyear"]=(
        df["date"].dt.isocalendar().week.astype(int)  
    )

    df["is_weekend"]=(
        df["dayofweek"]>=5     
    ).astype(int)

    df["route"]=(
        df["pickup"].astype(str)
        + "_"
        + df["delivery"].astype(str)
    )

    df["weight_per_mile"]=(
        df["weight"]/df["distance"].clip(lower=1)
    )

    df["distance_per_100"]=df["distance"]/100

    df["geo_distance"]= geo_dist(
        df["pickup_lat"],
        df["pickup_lon"],
        df["delivery_lat"],
        df["delivery_lon"]
    )

    df["dist_diff"]=(
        df["distance"] - df["geo_distance"]
    )

    
    if qs_by_date is not None:
        df["qs_date"]=df["date"].map(qs_by_date)
        df["quote_signal"]=df["quote_signal"].fillna(df["qs_date"])

   
    if "market_index" not in df.columns:
        df["market_index"]=np.nan

    for col in CAT_COLS:
        df[col]= (
            df[col].fillna("UNKNOWN").astype(str)
        )

    for col in ["weight","market_index"]:
        df[col+ "_missing_"]=(
            df[col].isna().astype(int)
        )

    excluded_cols= [
        "load_id",
        "posted_rate",
        "predicted_rate",   
        "date"
    ]

    df= df.drop(
        columns=excluded_cols,
        errors="ignore"
    )

    numeric_cols= df.select_dtypes(
        include= ["number"]
    ).columns.tolist()

    df[numeric_cols]= df[numeric_cols].replace(
        [np.inf, -np.inf],
        np.nan
    )

    if medians is None:      
        medians= df[numeric_cols].median()

    df[numeric_cols]=(
        df[numeric_cols].fillna(medians).fillna(0)
    )

    df= df[sorted(df.columns)]    

    return df,medians