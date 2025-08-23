from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta
import pandas as pd
import asyncio
import logging
from sqlalchemy.orm import Session

# Import our modules
import sys
sys.path.append('/opt/airflow/src')

from src.data.collectors import collect_all_news
from src.data.validators import validate_and_clean_articles
from src.data.processors import process_collected_articles
from src.models.classifier import classify_articles
from src.models.topic_model import perform_topic_analysis
from src.utils.database import get_db, Article, SessionLocal
from src.utils.logging_config import setup_logging, DataQualityMonitor

# Setup logging
setup_logging(log_level="INFO", log_file="logs/airflow_pipeline.log")
logger = logging.getLogger(__name__)

# Default arguments for the DAG
default_args = {
    'owner': 'news-intelligence',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

# Create the DAG
dag = DAG(
    'news_intelligence_pipeline',
    default_args=default_args,
    description='End-to-end news intelligence processing pipeline',
    schedule_interval='@hourly',  # Run every hour
    catchup=False,
    max_active_runs=1,
    tags=['news', 'ml', 'intelligence'],
)

def collect_news_task(**context):
    """Task to collect news articles"""
    logger.info("Starting news collection...")
    
    try:
        # Collect articles from all sources
        articles = asyncio.run(collect_all_news(hours_back=1))
        
        # Store in XCom for next task
        context['task_instance'].xcom_push(key='collected_articles', value=articles)
        
        logger.info(f"Successfully collected {len(articles)} articles")
        return len(articles)
        
    except Exception as e:
        logger.error(f"Error in news collection: {str(e)}")
        raise

def validate_and_clean_task(**context):
    """Task to validate and clean collected articles"""
    logger.info("Starting article validation and cleaning...")
    
    try:
        # Get articles from previous task
        articles = context['task_instance'].xcom_pull(key='collected_articles')
        
        if not articles:
            logger.warning("No articles to validate")
            return 0
        
        # Validate and clean
        valid_articles, invalid_articles = validate_and_clean_articles(articles)
        
        # Log validation results
        logger.info(f"Validation complete: {len(valid_articles)} valid, {len(invalid_articles)} invalid")
        
        # Store results
        context['task_instance'].xcom_push(key='valid_articles', value=valid_articles)
        context['task_instance'].xcom_push(key='invalid_articles', value=invalid_articles)
        
        return len(valid_articles)
        
    except Exception as e:
        logger.error(f"Error in validation: {str(e)}")
        raise

def process_articles_task(**context):
    """Task to process articles into structured format"""
    logger.info("Starting article processing...")
    
    try:
        # Get valid articles
        valid_articles = context['task_instance'].xcom_pull(key='valid_articles')
        
        if not valid_articles:
            logger.warning("No valid articles to process")
            return 0
        
        # Process articles
        df, processing_stats = process_collected_articles(valid_articles)
        
        # Save processed DataFrame
        processed_path = f"data/processed/articles_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        df.to_pickle(processed_path)
        
        # Store path and stats in XCom
        context['task_instance'].xcom_push(key='processed_data_path', value=processed_path)
        context['task_instance'].xcom_push(key='processing_stats', value=processing_stats)
        
        logger.info(f"Processing complete: {processing_stats}")
        return len(df)
        
    except Exception as e:
        logger.error(f"Error in processing: {str(e)}")
        raise

def classify_articles_task(**context):
    """Task to classify articles (category + sentiment)"""
    logger.info("Starting article classification...")
    
    try:
        # Get processed data path
        processed_path = context['task_instance'].xcom_pull(key='processed_data_path')
        
        if not processed_path:
            logger.warning("No processed data to classify")
            return 0
        
        # Load processed data
        df = pd.read_pickle(processed_path)
        
        # Perform classification
        df_classified = classify_articles(df)
        
        # Save classified data
        classified_path = f"data/processed/classified_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        df_classified.to_pickle(classified_path)
        
        # Store in XCom
        context['task_instance'].xcom_push(key='classified_data_path', value=classified_path)
        
        # Calculate average confidence
        avg_confidence = df_classified['category_confidence'].mean()
        logger.info(f"Classification complete. Average confidence: {avg_confidence:.3f}")
        
        return len(df_classified)
        
    except Exception as e:
        logger.error(f"Error in classification: {str(e)}")
        raise

def topic_modeling_task(**context):
    """Task to perform topic modeling"""
    logger.info("Starting topic modeling...")
    
    try:
        # Get classified data path
        classified_path = context['task_instance'].xcom_pull(key='classified_data_path')
        
        if not classified_path:
            logger.warning("No classified data for topic modeling")
            return 0
        
        # Load classified data
        df = pd.read_pickle(classified_path)
        
        # Perform topic analysis
        df_with_topics = perform_topic_analysis(df, save_model=True)
        
        # Save final data
        final_path = f"data/processed/final_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        df_with_topics.to_pickle(final_path)
        
        # Store in XCom
        context['task_instance'].xcom_push(key='final_data_path', value=final_path)
        
        logger.info("Topic modeling complete")
        return len(df_with_topics)
        
    except Exception as e:
        logger.error(f"Error in topic modeling: {str(e)}")
        raise

def save_to_database_task(**context):
    """Task to save processed articles to database"""
    logger.info("Starting database save...")
    
    try:
        # Get final data path
        final_path = context['task_instance'].xcom_pull(key='final_data_path')
        
        if not final_path:
            logger.warning("No final data to save")
            return 0
        
        # Load final data
        df = pd.read_pickle(final_path)
        
        # Save to database
        db = SessionLocal()
        saved_count = 0
        error_count = 0
        
        try:
            for _, row in df.iterrows():
                try:
                    # Check if article already exists
                    existing = db.query(Article).filter(Article.url == row['url']).first()
                    
                    if existing:
                        # Update existing article
                        existing.category = row.get('category')
                        existing.category_confidence = row.get('category_confidence')
                        existing.sentiment = row.get('sentiment')
                        existing.sentiment_score = row.get('sentiment_score')
                        existing.topics = str(row.get('topic_name', ''))
                        existing.is_processed = True
                    else:
                        # Create new article
                        article = Article(
                            title=row['title'],
                            content=row['content'],
                            url=row['url'],
                            source=row['source'],
                            published_date=row.get('published_date'),
                            category=row.get('category'),
                            category_confidence=row.get('category_confidence'),
                            sentiment=row.get('sentiment'),
                            sentiment_score=row.get('sentiment_score'),
                            topics=str(row.get('topic_name', '')),
                            is_processed=True
                        )
                        db.add(article)
                    
                    saved_count += 1
                    
                except Exception as e:
                    error_count += 1
                    logger.error(f"Error saving article {row.get('url', 'unknown')}: {str(e)}")
                    continue
            
            # Commit changes
            db.commit()
            
            # Log processing metrics
            processing_stats = context['task_instance'].xcom_pull(key='processing_stats')
            processing_time = processing_stats.get('processing_time', 0) if processing_stats else 0
            avg_confidence = df['category_confidence'].mean() if 'category_confidence' in df.columns else 0
            
            monitor = DataQualityMonitor(db)
            monitor.log_processing_metrics(
                articles_processed=saved_count,
                processing_time=processing_time,
                avg_confidence=avg_confidence,
                error_count=error_count
            )
            
        finally:
            db.close()
        
        logger.info(f"Database save complete: {saved_count} saved, {error_count} errors")
        return saved_count
        
    except Exception as e:
        logger.error(f"Error in database save: {str(e)}")
        raise

def cleanup_task(**context):
    """Task to cleanup temporary files and old data"""
    logger.info("Starting cleanup...")
    
    try:
        import glob
        import os
        from datetime import datetime, timedelta
        
        # Clean old processed files (keep files from last 7 days)
        cutoff_date = datetime.now() - timedelta(days=7)
        
        for pattern in ['data/processed/*.pkl', 'data/raw/*.json']:
            for file_path in glob.glob(pattern):
                try:
                    file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                    if file_time < cutoff_date:
                        os.remove(file_path)
                        logger.info(f"Removed old file: {file_path}")
                except Exception as e:
                    logger.warning(f"Could not remove file {file_path}: {str(e)}")
        
        logger.info("Cleanup complete")
        return "Success"
        
    except Exception as e:
        logger.error(f"Error in cleanup: {str(e)}")
        raise

# Define tasks
collect_task = PythonOperator(
    task_id='collect_news',
    python_callable=collect_news_task,
    dag=dag,
)

validate_task = PythonOperator(
    task_id='validate_and_clean',
    python_callable=validate_and_clean_task,
    dag=dag,
)

process_task = PythonOperator(
    task_id='process_articles',
    python_callable=process_articles_task,
    dag=dag,
)

classify_task = PythonOperator(
    task_id='classify_articles',
    python_callable=classify_articles_task,
    dag=dag,
)

topic_task = PythonOperator(
    task_id='topic_modeling',
    python_callable=topic_modeling_task,
    dag=dag,
)

save_task = PythonOperator(
    task_id='save_to_database',
    python_callable=save_to_database_task,
    dag=dag,
)

cleanup_task = PythonOperator(
    task_id='cleanup',
    python_callable=cleanup_task,
    dag=dag,
)

# Set task dependencies
collect_task >> validate_task >> process_task >> classify_task >> topic_task >> save_task >> cleanup_task

# Create a separate DAG for model training (runs daily)
training_dag = DAG(
    'model_training_pipeline',
    default_args=default_args,
    description='Model training and evaluation pipeline',
    schedule_interval='@daily',  # Run daily
    catchup=False,
    max_active_runs=1,
    tags=['news', 'ml', 'training'],
)

def retrain_models_task(**context):
    """Task to retrain models with accumulated data"""
    logger.info("Starting model retraining...")
    
    try:
        from src.models.trainer import ModelTrainer
        
        # Get recent data from database
        db = SessionLocal()
        
        try:
            # Get articles from last 7 days for training
            cutoff_date = datetime.now() - timedelta(days=7)
            articles = db.query(Article).filter(
                Article.collected_date >= cutoff_date,
                Article.is_processed == True
            ).all()
            
            if len(articles) < 100:  # Need minimum data for training
                logger.warning(f"Not enough data for training: {len(articles)} articles")
                return "Skipped - insufficient data"
            
            # Convert to DataFrame
            data = []
            for article in articles:
                data.append({
                    'title': article.title,
                    'content': article.content,
                    'combined_text': f"{article.title} {article.content}",
                    'category': article.category,
                    'sentiment': article.sentiment
                })
            
            df = pd.DataFrame(data)
            
            # Initialize trainer
            trainer = ModelTrainer()
            
            # Retrain classifier if we have category labels
            if df['category'].notna().sum() > 50:
                logger.info("Retraining classification model...")
                trainer.retrain_classifier(df)
            
            # Update topic model
            logger.info("Updating topic model...")
            trainer.update_topic_model(df)
            
        finally:
            db.close()
        
        logger.info("Model retraining complete")
        return "Success"
        
    except Exception as e:
        logger.error(f"Error in model retraining: {str(e)}")
        raise

retrain_task = PythonOperator(
    task_id='retrain_models',
    python_callable=retrain_models_task,
    dag=training_dag,
)