import logging
import sys
from datetime import datetime
import os

def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Setup comprehensive logging configuration"""
    
    # Create logs directory if it doesn't exist
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Configure logging format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    return root_logger

class DataQualityMonitor:
    def __init__(self, db_session):
        self.db_session = db_session
        self.logger = logging.getLogger(__name__)
    
    def log_processing_metrics(self, articles_processed: int, 
                              processing_time: float,
                              avg_confidence: float = 0.0,
                              error_count: int = 0):
        """Log processing metrics to database"""
        from src.utils.database import ProcessingMetrics
        
        metrics = ProcessingMetrics(
            articles_processed=articles_processed,
            processing_time=processing_time,
            avg_confidence=avg_confidence,
            error_count=error_count
        )
        
        self.db_session.add(metrics)
        self.db_session.commit()
        
        self.logger.info(f"Logged metrics: {articles_processed} articles, "
                        f"{processing_time:.2f}s, avg_conf: {avg_confidence:.3f}")
    
    def get_processing_stats(self, hours_back: int = 24) -> dict:
        """Get processing statistics for the last N hours"""
        from src.utils.database import ProcessingMetrics
        from sqlalchemy import func
        
        cutoff_time = datetime.utcnow() - timedelta(hours=hours_back)
        
        stats = self.db_session.query(
            func.sum(ProcessingMetrics.articles_processed).label('total_articles'),
            func.avg(ProcessingMetrics.processing_time).label('avg_processing_time'),
            func.avg(ProcessingMetrics.avg_confidence).label('avg_confidence'),
            func.sum(ProcessingMetrics.error_count).label('total_errors')
        ).filter(ProcessingMetrics.timestamp >= cutoff_time).first()
        
        return {
            'total_articles': stats.total_articles or 0,
            'avg_processing_time': float(stats.avg_processing_time or 0),
            'avg_confidence': float(stats.avg_confidence or 0),
            'total_errors': stats.total_errors or 0,
            'time_period': f"{hours_back} hours"
        }