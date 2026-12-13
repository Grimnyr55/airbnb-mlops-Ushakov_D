from model_training import read_s3_csv, perform_train_valid_test_split
from io import BytesIO
from unittest.mock import MagicMock
import pandas as pd
import pytest

def test_read_s3_csv(sample_data):
   mock_s3 = MagicMock()
   
   mock_s3.get_object.return_value = {
       'Body':BytesIO(b'''listing_id,snapshot_date,latitude,longitude,accommodates,bathrooms,bedrooms,beds,minimum_nights,neighbourhood_cleansed,property_type,room_type,price
                          846381013872498937,2026-09-17,51.59954,-0.0645,6,1.5,3.0,4.0,2.0,Haringey,Entire home,Entire home/apt,201.6
                          1297347987655075325,2026-03-21,51.51739757883649,0.0129532719033269,4,1.0,1.0,2.0,3.0,Newham,Entire rental unit,Entire home/apt,147.0
                          1230990949123993577,2026-06-19,51.37153485578524,-0.0975509360432624,2,1.0,,1.0,1.0,Croydon,Private room in rental unit,Private room,73.0''')
   } 
   test_df = read_s3_csv(mock_s3, 'bucket', 'key')

   assert test_df.shape == (3, 13)
   assert list(test_df.columns) == ['listing_id', 'snapshot_date', 'latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights', 'neighbourhood_cleansed', 'property_type', 'room_type', 'price']
   pd.testing.assert_frame_equal(test_df, sample_data)

   
def test_perform_train_valid_test_split(sample_data):
    X_train, y_train, X_valid, y_valid, X_test, y_test = perform_train_valid_test_split(sample_data)
    
    assert X_train.shape == (1, 11)
    assert 'listing_id' not in X_train.columns
    assert 'price' not in X_train.columns
    assert X_train['snapshot_date'].dt.month.unique() == 3
    assert X_train.index.equals(y_train.index)
    assert X_valid.shape == (1, 11)
    assert 'listing_id' not in X_valid.columns
    assert 'price' not in X_valid.columns
    assert X_valid['snapshot_date'].dt.month.unique() == 6
    assert X_valid.index.equals(y_valid.index)
    assert X_test.shape == (1, 11)
    assert 'listing_id' not in X_test.columns
    assert 'price' not in X_test.columns    
    assert X_test['snapshot_date'].dt.month.unique() == 9
    assert X_test.index.equals(y_test.index)
    assert len(X_train) + len(X_valid) + len(X_test) == len(sample_data)