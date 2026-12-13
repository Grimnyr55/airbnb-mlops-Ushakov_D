import pandas as pd
import pytest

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