from app import app
from fastapi.testclient import TestClient
import numpy as np

def test_post_predict():
    zapr_data = ({"snapshot_date": "2026-12-06",
                  "latitude": 52.65,
                  "longitude": -0.12,
                  "accommodates": 4,
                  "bathrooms": 5,
                  "bedrooms": 4,
                  "beds": 4,
                  "minimum_nights": 2,
                  "neighbourhood_cleansed": "Croydon",
                  "property_type": "Entire home",
                  "room_type": "Entire home/apt" })
    bad_zapr_data = ({
        'latitude': 260,
        'room_type': 'Entire home/apt'
    })
    with TestClient(app) as client:
        app_response = client.post('/predict',
                                   json = zapr_data)
        
        print(app_response.status_code)
        assert app_response.status_code == 200
        resp_body = app_response.json()
        assert np.all(np.isfinite(resp_body['price']))
        
        bad_app_response = client.post('/predict',
                                       json = bad_zapr_data)
        assert bad_app_response.status_code == 422
        