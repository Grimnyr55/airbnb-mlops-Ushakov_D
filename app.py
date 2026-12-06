import pickle
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from pathlib import Path
import pandas as pd
import os

@asynccontextmanager
async def lifespan(app):

    PATH_MODEL = Path(os.getenv('PATH_MODEL'))
    with PATH_MODEL.open("rb") as file:
        app.state.model = pickle.load(file)
    yield
    
app = FastAPI(title = "UD_Airbnb_regr", lifespan = lifespan)

class DataInput(BaseModel):
    model_config = ConfigDict(extra = 'forbid', strict = True)
    snapshot_date: str
    latitude: float
    longitude: float
    accommodates: int = Field(gt = 0)
    bathrooms: FiniteFloat = Field(gt = 0)
    bedrooms: FiniteFloat = Field(gt = 0)
    beds: FiniteFloat = Field(gt = 0)
    minimum_nights: FiniteFloat = Field(gt = 0)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str
        
class PredOutput(BaseModel):
     price: float
 
@app.post("/predict", response_model = PredOutput)
def predict(data: DataInput):
    data_df = pd.DataFrame(data, columns = [app.state.model.feature_names_in_])
    pred_price = app.state.model.predict(data)
    return {"price": float(pred_price)}
    