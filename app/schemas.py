"""Pydantic schemas: FastAPI checks every request against these before it reaches the model."""
from pydantic import BaseModel, ConfigDict, Field

# Default example: the first district in the dataset, in Berkeley, CA
BERKELEY_EXAMPLE = {
    "med_inc": 8.3252,
    "house_age": 41.0,
    "ave_rooms": 6.984127,
    "ave_bedrms": 1.02381,
    "population": 322.0,
    "ave_occup": 2.555556,
    "latitude": 37.88,
    "longitude": -122.23,
}


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": BERKELEY_EXAMPLE})

    med_inc: float = Field(..., gt=0, le=20, description="Median income in the block, in $10,000s")
    house_age: float = Field(..., ge=0, le=100, description="Median house age in years")
    ave_rooms: float = Field(..., gt=0, le=200, description="Average rooms per household")
    ave_bedrms: float = Field(..., gt=0, le=50, description="Average bedrooms per household")
    population: float = Field(..., ge=1, le=50_000, description="People living in the block")
    ave_occup: float = Field(..., gt=0, le=1_500, description="Average people per household")
    latitude: float = Field(..., ge=32, le=42, description="Latitude (California only)")
    longitude: float = Field(..., ge=-125, le=-114, description="Longitude (California only)")

    def as_row(self) -> list[float]:
        """Values in the same order the model was trained on."""
        return [
            self.med_inc, self.house_age, self.ave_rooms, self.ave_bedrms,
            self.population, self.ave_occup, self.latitude, self.longitude,
        ]


class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Predicted median house value in US dollars")
    model: str
