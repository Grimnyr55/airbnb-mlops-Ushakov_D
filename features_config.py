# Этот скрипт я сделал для переноса функции по добавлению новых признаков в api приложение и в целом для синхронзации путей и функций 
# (как было в семинаре)

import pandas as pd
import os
from pathlib import Path

PATH_MODEL = Path(os.getenv('PATH_MODEL', './artifacts/model.pkl'))
def get_new_feature(df):
    
    res_df = df.copy()
    res_df['snapshot_date'] = pd.to_datetime(res_df['snapshot_date'])
    res_df['month'] = res_df['snapshot_date'].dt.month
    res_df['month'] = res_df['month'].astype('category')
    res_df = res_df.drop(columns = ['snapshot_date'])
    return res_df