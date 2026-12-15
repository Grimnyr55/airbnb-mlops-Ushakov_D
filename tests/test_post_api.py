from app import app
from fastapi.testclient import TestClient
import numpy as np
from contextlib import asynccontextmanager

class podstavn_api: 
    def __init__(self, columns):
        self.feature_names_in_ = columns # Чтобы корректно симмитировать момент с обработкой входящих данных в нашем app 
                  
    def predict(self, data):
        usl_response = np.zeros(len(data), dtype = float)
        return usl_response   
        
def test_post_predict(monkeypatch):
    # Для недопущения попытки скачивания полностью обученной модели нам придётся менять модель прямо при активации app
    @asynccontextmanager
    async def podstavn_lifespan(app):
        app.state.model = podstavn_api(list(zapr_data.keys())) 
        yield
     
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
    
    monkeypatch.setattr(app.router, 'lifespan_context', podstavn_lifespan)
    
    with TestClient(app) as client:
        app_response = client.post('/predict',
                                   json = zapr_data)
        
        assert app_response.status_code == 200
        resp_body = app_response.json()
        assert resp_body['price'] == 0.0
                
        bad_app_response = client.post('/predict',
                                       json = bad_zapr_data)
        assert bad_app_response.status_code == 422              
          