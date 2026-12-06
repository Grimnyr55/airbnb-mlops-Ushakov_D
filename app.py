import pickle
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from pathlib import Path
import pandas as pd
from features_config import get_new_feature, PATH_MODEL
import os

@asynccontextmanager
async def lifespan(app):

    PATH_MODEL = Path(PATH_MODEL)
    with PATH_MODEL.open("rb") as file:
        app.state.model = pickle.load(file)
    yield
    
app = FastAPI(title = "UD_Airbnb_regr", lifespan = lifespan)

class DataInput(BaseModel):
    model_config = ConfigDict(extra = 'forbid', strict = True)
    snapshot_date: str
    latitude: FiniteFloat = Field(ge = -90, le = 90)
    longitude: FiniteFloat = Field(ge = 0, le = 180)
    accommodates: int = Field(gt = 0)
    bathrooms: FiniteFloat = Field(ge = 0)
    bedrooms: FiniteFloat = Field(ge = 0)
    beds: FiniteFloat = Field(ge = 0)
    minimum_nights: FiniteFloat = Field(gt = 0)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str
        
class PredOutput(BaseModel):
     price: float
 
@app.post("/predict", response_model = PredOutput)
def predict(data: DataInput):
    data_df = pd.DataFrame([data.model_dump()], columns = list(app.state.model.feature_names_in_))
    pred_price = app.state.model.predict(data_df)
    return {"price": float(pred_price[0])}
    