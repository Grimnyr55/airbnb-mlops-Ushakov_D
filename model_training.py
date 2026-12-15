"""Обучаем и сохраняем Pipeline - для использования в рамках контейнера

Зависимости: см. README.md и requirements.txt
Запуск: python model_training.py
По итогу выполнения скрипта выведутся метрики модели на тестовых данных и сама модель сохраниться в файл model.pkl в нужную директорию
"""

from pathlib import Path
import boto3
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
import os
from dotenv import load_dotenv
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, KFold, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error, r2_score
import json
import pickle
import argparse
from features_config import PATH_MODEL

# Объявим нужные функции
def read_s3_csv(s3, bucket, key):
    
    response = s3.get_object(Bucket = bucket, Key = key)
    read_s3_csv = pd.read_csv(response['Body'])
    return(read_s3_csv)

def get_model_metrics(model_name, predictions, real_answers):
    MAE = mean_absolute_error(real_answers, predictions)
    MAPE = mean_absolute_percentage_error(real_answers, predictions)
    RMSE = root_mean_squared_error(real_answers, predictions)
    R2 = r2_score(real_answers, predictions)
    
    res_dict = {'MAE':MAE, 'MAPE':MAPE, 'RMSE':RMSE, 'R2':R2}
    res = pd.Series(res_dict, name = model_name)
    return res

# Разделяем данные на обучающую, валидационную и тестовую выборки
def perform_train_valid_test_split(df_s3):
    
    df_s3['snapshot_date'] = pd.to_datetime(df_s3['snapshot_date'])

    train = df_s3[df_s3['snapshot_date'].dt.month == 3]
    X_train = train.drop(columns = ['price', 'listing_id'])
    y_train = train['price']

    valid = df_s3[df_s3['snapshot_date'].dt.month == 6]
    X_valid = valid.drop(columns = ['price', 'listing_id'])
    y_valid = valid['price']

    test = df_s3[df_s3['snapshot_date'].dt.month == 9]
    X_test = test.drop(columns = ['price', 'listing_id'])
    y_test = test['price']
    
    return X_train, y_train, X_valid, y_valid, X_test, y_test

# Формируем Pipeline предобработки
def get_pipeline_predobr(X_train):
    chisl_priznaki = X_train.select_dtypes(include = ['float64', 'int64']).columns
    chisl_obr_pipeline = Pipeline([
        ('chisl_propusk', SimpleImputer(strategy = 'median')),
        ('chisl_obr', StandardScaler())
    ])

    cols_to_encode = X_train.select_dtypes(include = ['str', 'category']).nunique().loc[lambda x: x > 5].index.to_list()
    cols_to_OHE = X_train.select_dtypes(include = ['str', 'category']).nunique().loc[lambda x: x <= 5].index.to_list()

    text_obr_te_pipeline = Pipeline([
        ('text_propusk', SimpleImputer(strategy = 'constant', fill_value = 'no data')),
        ('text_obr_te', TargetEncoder(cv = KFold(n_splits = 5, shuffle = True, random_state = 52))), 
        ('res_obr', StandardScaler())
    ])

    text_obr_ohe_pipeline = Pipeline([
        ('text_propusk', SimpleImputer(strategy = 'constant', fill_value = 'no data')),
        ('text_obr_ohe', OneHotEncoder(drop = 'first', handle_unknown = 'ignore', sparse_output = False))
    ])

    full_obr_pipeline = Pipeline([
        ('obr_pipeline', ColumnTransformer([
        ('chisl_obr', chisl_obr_pipeline, chisl_priznaki),
        ('text_obr_te', text_obr_te_pipeline, cols_to_encode),
        ('text_obr_ohe', text_obr_ohe_pipeline, cols_to_OHE)
    ], remainder='drop'))
    ])
    
    return full_obr_pipeline

# Обработаем данные (Pipeline'ом) и обучим Pipeline модели
def get_train_fin_pipeleine(full_obr_pipeline, params, X_train, y_train):
    itog_pipe = Pipeline([
        ('obr_priz', full_obr_pipeline),
        ('model', RandomForestRegressor())
    ])
    itog_pipe.set_params(**params)
    itog_pipe.fit(X_train, y_train)
    
    return itog_pipe  
        
def main():
    # Получим переданные в скрипт параметры через Argparser
    parser = argparse.ArgumentParser(description = 'Сформировать и обучить выбранный Pipeline')
    parser.add_argument("--params", default = './params/model_best_params.json')
    args = parser.parse_args()
    
    # Загружаем данные из S3
    load_dotenv('sec_keys.env')
    SECRET_KEY = os.getenv('SECRET_KEY')
    ACCESS_KEY = os.getenv('ACCESS_KEY')
    S3_BUCKET =  os.getenv('S3_BUCKET')
    S3_KEY = os.getenv('S3_KEY')
    ENDPOINT_URL = os.getenv('ENDPOINT_URL')

    s3 = boto3.client(
        "s3",
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        region_name="ru-central1",
    )
    
    df_s3 = read_s3_csv(s3, S3_BUCKET, S3_KEY)
    X_train, y_train, X_valid, y_valid, X_test, y_test = perform_train_valid_test_split(df_s3)
    
    full_obr_pipeline = get_pipeline_predobr(X_train)
    
    # Получим гиперпараметры
    params_dir = Path(args.params)
    with open(params_dir, 'r') as param_file:
        best_params = json.load(param_file)
        
    itog_pipe = get_train_fin_pipeleine(full_obr_pipeline, best_params, X_train, y_train)    
    
    # Выгрузим итоговую модель
    output = Path(PATH_MODEL)
    output.parent.mkdir(parents = True, exist_ok = True)
    with output.open('wb') as model_file:
        pickle.dump(itog_pipe, model_file)
    
    print('Оценка обученной модели на тестовых данных:')
    print(get_model_metrics('itog_RF', itog_pipe.predict(X_test), y_test))    

if __name__ == '__main__':
    main()