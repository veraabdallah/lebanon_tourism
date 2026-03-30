from fastapi import FastAPI
from tools import find_hotel, estimate_taxi, get_bus_schedule
from tools import HotelRequest, TaxiRequest, BusRequest

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/tools/find_hotel")
def hotel(req: HotelRequest):
    return find_hotel(req)

@app.post("/tools/estimate_taxi")
def taxi(req: TaxiRequest):
    return estimate_taxi(req)

@app.post("/tools/get_bus_schedule")
def bus(req: BusRequest):
    return get_bus_schedule(req)