"""Обучаем и сохраняем Pipeline - для использования в рамках контейнера

Запуск: см. README.md
По итогу выполнения скрипта выведутся метрики модели на тестовых данных и сама модель сохраниться в файл model.pkl
"""

from pathlib import Path
import boto3
import pandas as pd
import numpy as np
from botocore.exceptions import BotoCoreError, ClientError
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

BASE_DIRECTORY = Path(__file__).resolve().parent

# Объявим нужные функции
def read_s3_csv(s3, bucket, key):
    
    response = s3.get_object(Bucket = bucket, Key = key)
    read_s3_csv = pd.read_csv(response['Body'])
    return(read_s3_csv)

def read_data(s3, bucket, key, local_path = (BASE_DIRECTORY / 'data/train.csv')): # Подумай, возможно лучше убрать
    try:
       read_s3_csv(s3, bucket, key)
    except BotoCoreError:
       if local_path:
          print('BotoCoreError - переходим к локальному файлу')
          return(pd.read_csv(local_path))
       else:
          raise BotoCoreError()     
    except ClientError:
       if local_path:
          print('ClientError - переходим к локальному файлу')
          return(pd.read_csv(local_path))
       else:
          raise ClientError()         
    except OSError:
        if local_path:
          print('OSError - переходим к локальному файлу')
          return(pd.read_csv(local_path))
        else:
          raise OSError()        
    return(read_s3_csv(s3, bucket, key))

def get_new_feature(df):
    
    res_df = df.copy()
    res_df['snapshot_date'] = pd.to_datetime(res_df['snapshot_date'])
    res_df['month'] = res_df['snapshot_date'].dt.month
    res_df['month'] = res_df['month'].astype('category')
    res_df = res_df.drop(columns = ['snapshot_date'])
    return res_df

def get_model_metrics(model_name, predictions, real_answers):
    MAE = mean_absolute_error(real_answers, predictions)
    MAPE = mean_absolute_percentage_error(real_answers, predictions)
    RMSE = root_mean_squared_error(real_answers, predictions)
    R2 = r2_score(real_answers, predictions)
    
    res_dict = {'MAE':MAE, 'MAPE':MAPE, 'RMSE':RMSE, 'R2':R2}
    res = pd.Series(res_dict, name = model_name)
    return res

def main():
    parser = argparse.ArgumentParser(description = 'Сформировать и обучить выбранный Pipeline')
    parser.add_argument("--params", default = './params/model_best_params.json')
    parser.add_argument("--output-dir", default = './artifacts')
    args = parser.parse_args()
    # Загружаем данные из S3
    load_dotenv('sec_keys.env')
    KEY_ID = os.getenv('KEY_ID')
    ACCESS_KEY = os.getenv('ACCESS_KEY')
    S3_BUCKET =  os.getenv('S3_BUCKET')
    S3_KEY = os.getenv('S3_KEY')
    ENDPOINT_URL = os.getenv('ENDPOINT_URL')

    s3 = boto3.client(
        "s3",
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=KEY_ID,
        aws_secret_access_key=ACCESS_KEY,
        region_name="ru-central1",
    )
    
    df_s3 = read_data(s3, S3_BUCKET, S3_KEY)
    # Разделяем данные на обучающую, валидационную и тестовую выборки
    X = df_s3.drop(columns = ['price', 'listing_id'])
    groups = df_s3['listing_id']
    y = df_s3['price']

    group_split = GroupShuffleSplit(n_splits = 1, test_size = 0.4, random_state = 52)

    train_idx, rest_idx = next(group_split.split(X, y, groups))

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_rest, y_rest = X.iloc[rest_idx], y.iloc[rest_idx]

    group_split_rest = groups.iloc[rest_idx]

    Group_split_rest = GroupShuffleSplit(n_splits = 1, test_size = 0.5, random_state = 52)

    test_idx, val_idx = next(Group_split_rest.split(X_rest, y_rest, group_split_rest))

    X_val, y_val = X_rest.iloc[val_idx], y_rest.iloc[val_idx]
    X_test, y_test = X_rest.iloc[test_idx], y_rest.iloc[test_idx]
    
    # Формируем Pipeline предобработки
    X_train_form = get_new_feature(X_train)
    chisl_priznaki = X_train_form.select_dtypes(include = ['float64', 'int64']).columns
    chisl_obr_pipeline = Pipeline([
        ('chisl_propusk', SimpleImputer(strategy = 'median')),
        ('chisl_obr', StandardScaler())
    ])

    cols_to_encode = X_train_form.select_dtypes(include = ['str', 'category']).nunique().loc[lambda x: x > 5].index.to_list()
    cols_to_OHE = X_train_form.select_dtypes(include = ['str', 'category']).nunique().loc[lambda x: x <= 5].index.to_list()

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
        ('new_features', FunctionTransformer(get_new_feature)),
        ('obr_pipeline', ColumnTransformer([
        ('chisl_obr', chisl_obr_pipeline, chisl_priznaki),
        ('text_obr_te', text_obr_te_pipeline, cols_to_encode),
        ('text_obr_ohe', text_obr_ohe_pipeline, cols_to_OHE)
    ], remainder='drop'))
    ])
    
    # Получим гиперпараметры
    params_dir = Path(args.params)
    with open(params_dir, 'r') as param_file:
        best_params = json.load(param_file)
        
    # Обработаем данные (Pipeline'ом) и обучим Pipeline модели
    itog_pipe = Pipeline([
        ('obr_priz', full_obr_pipeline),
        ('model', RandomForestRegressor())
    ])
    itog_pipe.set_params(**best_params)
    itog_pipe.fit(X_train, y_train)
    
    # Выгрузим итоговую модель
    output = Path(args.output_dir)
    itog_model_path = (output / 'model.pkl')
    with itog_model_path.open('wb') as model_file:
        pickle.dump(itog_pipe, model_file)
    
    print('Оценка обученной модели на тестовых данных:')
    print(get_model_metrics('itog_RF', itog_pipe.predict(X_test), y_test))    

if __name__ == '__main__':
    main()