import os
from pydantic import BaseSettings

class Settings(BaseSettings):
    # Database
    DATABASE_URL: str = "postgresql://airflow:airflow@localhost:5432/news_intelligence"
    
    # API Keys
    NEWSAPI_KEY: str = os.getenv("NEWSAPI_KEY", "")
    GUARDIAN_API_KEY: str = os.getenv("GUARDIAN_API_KEY", "")
    
    # Model Settings
    MODEL_DIR: str = "data/models"
    BATCH_SIZE: int = 32
    MAX_LENGTH: int = 512
    
    # Processing
    MAX_ARTICLES_PER_BATCH: int = 1000
    PROCESSING_INTERVAL_HOURS: int = 1
    
    # Paths
    RAW_DATA_DIR: str = "data/raw"
    PROCESSED_DATA_DIR: str = "data/processed"
    
    class Config:
        env_file = ".env"

settings = Settings()