import pandas as pd
import pytest
from model_training import perform_train_valid_test_split, get_model_metrics, get_train_fin_pipeleine, get_pipeline_predobr

@pytest.fixture
def sample_data():
    return pd.DataFrame({
                        'listing_id':[846381013872498937, 1297347987655075325, 1230990949123993577],
                        'snapshot_date': ['2026-09-17', '2026-03-21', '2026-06-19'],
                        'latitude': [51.59954, 51.51739757883649, 51.37153485578524],
                        'longitude': [-0.0645, 0.0129532719033269, -0.0975509360432624],
                        'accommodates': [6, 4, 2],
                        'bathrooms': [1.5, 1.0, 1.0],
                        'bedrooms': [3.0, 1.0, None],
                        'beds': [4.0, 2.0, 1.0],
                        'minimum_nights': [2.0, 3.0, 1.0],
                        'neighbourhood_cleansed': ['Haringey', 'Newham', 'Croydon'],
                        'property_type': ['Entire home', 'Entire rental unit', 'Private room in rental unit'],
                        'room_type': ['Entire home/apt', 'Entire home/apt', 'Private room'],
                        'price': [201.6, 147.0, 73.0]
    })
    
@pytest.fixture
def split_sample_data(sample_data):
    X_train, y_train, X_valid, y_valid, X_test, y_test = perform_train_valid_test_split(sample_data)
    return X_train, y_train, X_valid, y_valid, X_test, y_test

@pytest.fixture
def trained_pipeline(split_sample_data):
   X_train, y_train, X_valid, y_valid, X_test, y_test = split_sample_data
   params = {'model__random_state': 5} # Возьмём стандартные + закрепим random_state
   predobr_pipeline = get_pipeline_predobr(X_train)
   res_pipeline = get_train_fin_pipeleine(predobr_pipeline, params, X_train, y_train)
   return res_pipeline 