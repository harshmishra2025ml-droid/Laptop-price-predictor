# backend.py
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import pandas as pd

app = FastAPI(title="Laptop Price Predictor API")

pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

class LaptopConfig(BaseModel):
    Company: str
    TypeName: str
    Inches: float
    Ram: int
    Weight: float
    Touchscreen: int        # 0 or 1
    IPS: int                # 0 or 1
    ppi: float
    CpuBrand: str
    CpuType: str
    GpuBrand: str
    OS: str
    SSD: int
    HDD: int
    Flash: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "Company": "Apple",
                "TypeName": "Ultrabook",
                "Inches": 13.3,
                "Ram": 8,
                "Weight": 1.37,
                "Touchscreen": 0,
                "IPS": 1,
                "ppi": 226.0,
                "CpuBrand": "Intel Core i5",
                "CpuType": "i5",
                "GpuBrand": "Intel",
                "OS": "Mac",
                "SSD": 128,
                "HDD": 0,
                "Flash": 0
            }
        }
    }


@app.post("/predict")
def predict(cfg: LaptopConfig):
    query = pd.DataFrame([{
        'Company': cfg.Company,
        'TypeName': cfg.TypeName,
        'Inches': cfg.Inches,
        'Ram': cfg.Ram,
        'Weight': cfg.Weight,
        'Touchscreen': cfg.Touchscreen,
        'IPS': cfg.IPS,
        'ppi': cfg.ppi,
        'Cpu Brand': cfg.CpuBrand,
        'Cpu Type': cfg.CpuType,
        'Gpu Brand': cfg.GpuBrand,
        'OS': cfg.OS,
        'SSD': cfg.SSD,
        'HDD': cfg.HDD,
        'Flash': cfg.Flash
    }])
    price = float(np.exp(pipe.predict(query)[0]))
    return {"price": round(price, 2)}