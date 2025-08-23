from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from config.config import settings

engine = create_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Article(Base):
    __tablename__ = "articles"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    content = Column(Text)
    url = Column(String, unique=True, index=True)
    source = Column(String)
    published_date = Column(DateTime)
    collected_date = Column(DateTime, default=datetime.utcnow)
    
    # ML Results
    category = Column(String)
    category_confidence = Column(Float)
    sentiment = Column(String)
    sentiment_score = Column(Float)
    topics = Column(Text)  # JSON string
    
    # Processing Status
    is_processed = Column(Boolean, default=False)
    processing_errors = Column(Text)

class ProcessingMetrics(Base):
    __tablename__ = "processing_metrics"
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    articles_processed = Column(Integer)
    processing_time = Column(Float)
    avg_confidence = Column(Float)
    error_count = Column(Integer)

# Create tables
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()