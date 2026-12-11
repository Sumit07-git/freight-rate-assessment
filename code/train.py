import os
import sys  
import json
import subprocess
import warnings
import numpy as np
import pandas as pd 
import joblib
from catboost import CatBoostRegressor,Pool
from sklearn.metrics import(
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

sys.path.insert(
    0,
    os.path.dirname(os.path.abspath(__file__))
)

from features import(
    feature,
    build_city_map,
    city_cords,
    date_signal,   
    CAT_COLS,
)

warnings.filterwarnings("ignore")

BASE_DIR= os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR= os.path.join(BASE_DIR,"data")
OUTPUT_DIR= os.path.join(BASE_DIR,"outputs")
SCORER_DIR= os.path.join(OUTPUT_DIR,"scorer_results")

for directory in [
    OUTPUT_DIR,
    SCORER_DIR
]:
    os.makedirs(directory,exist_ok=True)

train_path= os.path.join(DATA_DIR,"train-test.csv")
validation_path=os.path.join(DATA_DIR,"validation.csv")

template_path= os.path.join(
    DATA_DIR,
    "validation-predictions-template.csv"
)

december_path= os.path.join(
    DATA_DIR,
    "december-chart-inputs.csv"
)

train=pd.read_csv(train_path)
validation=pd.read_csv(validation_path)
template=pd.read_csv(template_path)
december=pd.read_csv(december_path)

train["date"]= pd.to_datetime(train["date"])
validation["date"]=pd.to_datetime(validation["date"])
december["date"]=pd.to_datetime(december["date"])

print("Train Data:",train.shape)
print("Validation Data:",validation.shape)
print("December Data:",december.shape)

print("Missing Values:",train.isnull().sum())  ##missing values
print("Duplicate rows:",train.duplicated().sum())  ##for duplicate rows

print("Duplicate load id:",train["load_id"].duplicated().sum())  ##duplicated load ids

print("Count Negative weights:",(train["weight"]<0).sum())  ##negative weights
print("Date range:",train["date"].min(), "to" , train["date"].max())

print(train["posted_rate"].isnull().sum())  
print(train["posted_rate"].describe())

city_map= build_city_map(train)
qs_by_date=date_signal(train,validation)

training_data= train[train["date"]<"2025-10-01"].copy()
validation_data= train[train["date"]>="2025-10-01"].copy()

if training_data.empty or validation_data.empty:
    raise ValueError("Training or split is empty")

print("Training rows:",len(training_data))
print("Holdout rows:",len(validation_data))

X_train,medians=feature(training_data,qs_by_date=qs_by_date)   

X_valid,_=feature(validation_data,medians,qs_by_date)          
y_train = training_data["posted_rate"]
y_valid = validation_data["posted_rate"]


model = CatBoostRegressor(
    iterations=1500,
    learning_rate=0.04,
    depth=8,
    loss_function="MAE",
    eval_metric="MAE",
    l2_leaf_reg=6,
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

train_pool = Pool(
    X_train,
    np.log(y_train),   
    cat_features=CAT_COLS
)

valid_pool = Pool(
    X_valid,
    np.log(y_valid),  
    cat_features=CAT_COLS
)

model.fit(
    train_pool,
    eval_set=valid_pool,
    early_stopping_rounds=100,
    verbose=100
)

valid_predictions=np.exp(model.predict(X_valid))  

mae=mean_absolute_error(y_valid,valid_predictions)
rmse=np.sqrt(mean_squared_error(y_valid,valid_predictions))
r2=r2_score(y_valid,valid_predictions)   

print("mae:", round(mae,2))
print("rmse:", round(rmse,2))
print("r2:", round(r2,4))

best_iterations = max(1, int(model.best_iteration_) + 1)  
print("Best Iteration:",best_iterations) 

X_full,final_mod=feature(train,qs_by_date=qs_by_date)
final_model=CatBoostRegressor(
    iterations=best_iterations,
    learning_rate=0.04,
    depth=8,
    loss_function="MAE",
    eval_metric="MAE",
    l2_leaf_reg=6,
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)
final_model.fit(Pool(X_full,np.log(train["posted_rate"]),cat_features=CAT_COLS))

X_test, _ = feature(validation, final_mod, qs_by_date)   
pred = np.maximum(np.exp(final_model.predict(X_test)), 1.0)

prediction_path= os.path.join(OUTPUT_DIR,"validation_predictions.csv")  
pd.DataFrame({"load_id": template["load_id"],"predicted_rate":pred.round(2)}).to_csv(prediction_path,index=False)

dec_pred=city_cords(december.drop(columns=["predicted_rate"],errors="ignore"),city_map)
dec_pred["quote_signal"]= np.nan
X_dec, _=feature(dec_pred,final_mod,qs_by_date)
dec_pred = np.maximum(np.exp(final_model.predict(X_dec)), 1.0)

dec_out = december[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
dec_out["predicted_rate"] = dec_pred.round(2)
dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
december_path = os.path.join(OUTPUT_DIR, "december_predictions.csv")
dec_out.to_csv(december_path, index=False)

subprocess.run([sys.executable, os.path.join(BASE_DIR, "score.py"),
                "--predictions", prediction_path,
                "--december-predictions", december_path,
                "--output-dir", SCORER_DIR], check=True)

print("Predictions",prediction_path)
print("Chart:", os.path.join(SCORER_DIR, "candidate_december.png"))