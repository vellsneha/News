import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from src.models.classifier import NewsClassifier, SentimentAnalyzer
from src.models.topic_model import NewsTopicModeling
from config.config import settings

logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self):
        self.models_dir = settings.MODEL_DIR
        os.makedirs(self.models_dir, exist_ok=True)
    
    def retrain_classifier(self, df: pd.DataFrame, test_size: float = 0.2) -> Dict:
        """Retrain the news classifier with new data"""
        logger.info(f"Retraining classifier with {len(df)} articles")
        
        try:
            # Initialize classifier
            classifier = NewsClassifier()
            classifier.load_pretrained_model()
            
            # Prepare training data
            train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
            
            # Create training dataset
            train_dataset = classifier.prepare_training_data(train_df)
            test_dataset = classifier.prepare_training_data(test_df) if len(test_df) > 0 else None
            
            # Train model
            trainer = classifier.train_model(
                train_dataset=train_dataset,
                eval_dataset=test_dataset,
                epochs=2,  # Fewer epochs for retraining
                batch_size=16
            )
            
            # Evaluate on test set
            if test_dataset:
                test_predictions = classifier.predict(test_df['combined_text'].tolist())
                
                # Calculate metrics
                y_true = [classifier.label_encoder.transform([pred['predicted_category']])[0] 
                         for pred in test_predictions]
                y_pred = [pred['predicted_category'] for pred in test_predictions]
                
                # Generate classification report
                report = classification_report(y_true, y_pred, output_dict=True)
                
                results = {
                    'training_samples': len(train_df),
                    'test_samples': len(test_df),
                    'accuracy': report['accuracy'],
                    'f1_weighted': report['weighted avg']['f1-score'],
                    'retrained_at': datetime.now().isoformat()
                }
                
                logger.info(f"Retraining complete: Accuracy={results['accuracy']:.3f}, "
                           f"F1={results['f1_weighted']:.3f}")
                
                return results
            else:
                return {
                    'training_samples': len(train_df),
                    'test_samples': 0,
                    'retrained_at': datetime.now().isoformat()
                }
                
        except Exception as e:
            logger.error(f"Error in classifier retraining: {str(e)}")
            raise
    
    def update_topic_model(self, df: pd.DataFrame) -> Dict:
        """Update topic model with new data"""
        logger.info(f"Updating topic model with {len(df)} articles")
        
        try:
            # Initialize topic model
            topic_model = NewsTopicModeling()
            
            # Try to load existing model
            latest_model_path = self._get_latest_model_path('bertopic')
            
            if latest_model_path:
                logger.info(f"Loading existing topic model: {latest_model_path}")
                topic_model.load_model(latest_model_path)
                
                # Update with new data (partial fit)
                texts = df['combined_text'].tolist()
                topics, probabilities = topic_model.predict_topics(texts)
                
                # If we have enough new diverse content, refit the model
                unique_topics = len(set(topics))
                if unique_topics < 3 or len(df) > 500:  # Refit conditions
                    logger.info("Refitting topic model with new data...")
                    topics, probabilities = topic_model.fit_topics(texts)
            else:
                # No existing model, fit new one
                logger.info("No existing topic model found, fitting new one...")
                texts = df['combined_text'].tolist()
                topics, probabilities = topic_model.fit_topics(texts)
            
            # Save updated model
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            model_path = f"{self.models_dir}/bertopic_{timestamp}"
            topic_model.save_model(model_path)
            
            # Get topic statistics
            topic_info = topic_model.get_topic_info()
            
            results = {
                'total_articles': len(df),
                'num_topics': len(topic_info),
                'model_path': model_path,
                'updated_at': datetime.now().isoformat()
            }
            
            logger.info(f"Topic model update complete: {results['num_topics']} topics discovered")
            return results
            
        except Exception as e:
            logger.error(f"Error in topic model update: {str(e)}")
            raise
    
    def _get_latest_model_path(self, model_type: str) -> Optional[str]:
        """Get path to the latest model of specified type"""
        import glob
        
        pattern = f"{self.models_dir}/{model_type}_*"
        model_paths = glob.glob(pattern)
        
        if not model_paths:
            return None
        
        # Sort by modification time and get the latest
        latest_path = max(model_paths, key=os.path.getmtime)
        return latest_path
    
    def evaluate_model_performance(self, df: pd.DataFrame) -> Dict:
        """Evaluate current model performance on recent data"""
        logger.info("Evaluating model performance...")
        
        try:
            results = {}
            
            # Evaluate classifier
            classifier = NewsClassifier()
            classifier.load_pretrained_model()
            
            texts = df['combined_text'].tolist()
            predictions = classifier.predict(texts, return_probabilities=True)
            
            # Calculate confidence statistics
            confidences = [pred['confidence'] for pred in predictions]
            results['classifier'] = {
                'avg_confidence': np.mean(confidences),
                'min_confidence': np.min(confidences),
                'max_confidence': np.max(confidences),
                'low_confidence_count': sum(1 for c in confidences if c < 0.7)
            }
            
            # Evaluate sentiment analyzer
            sentiment_analyzer = SentimentAnalyzer()
            sentiment_analyzer.load_model()
            
            sentiment_results = sentiment_analyzer.analyze_sentiment(texts)
            sentiment_confidences = [res['confidence'] for res in sentiment_results]
            
            results['sentiment'] = {
                'avg_confidence': np.mean(sentiment_confidences),
                'sentiment_distribution': {
                    'positive': sum(1 for res in sentiment_results if res['sentiment'] == 'positive'),
                    'neutral': sum(1 for res in sentiment_results if res['sentiment'] == 'neutral'),
                    'negative': sum(1 for res in sentiment_results if res['sentiment'] == 'negative')
                }
            }
            
            # Topic model evaluation
            topic_model_path = self._get_latest_model_path('bertopic')
            if topic_model_path:
                topic_model = NewsTopicModeling()
                topic_model.load_model(topic_model_path)
                
                topics, probabilities = topic_model.predict_topics(texts)
                
                results['topics'] = {
                    'avg_probability': np.mean(probabilities),
                    'num_unique_topics': len(set(topics)),
                    'uncategorized_count': sum(1 for t in topics if t == -1)
                }
            
            results['evaluation_timestamp'] = datetime.now().isoformat()
            
            logger.info("Model performance evaluation complete")
            return results
            
        except Exception as e:
            logger.error(f"Error in model evaluation: {str(e)}")
            raise

def train_initial_models(sample_data_path: str = None) -> Dict:
    """Train initial models - useful for first setup"""
    logger.info("Training initial models...")
    
    try:
        trainer = ModelTrainer()
        
        # If no sample data provided, use dummy data for demonstration
        if not sample_data_path:
            logger.info("No sample data provided, creating dummy dataset...")
            
            # Create sample news data for initial training
            sample_data = {
                'title': [
                    'Government announces new economic policy',
                    'Tech company releases innovative software',
                    'Sports team wins championship game',
                    'New medical breakthrough discovered',
                    'Entertainment industry awards ceremony',
                ] * 20,  # Repeat to get enough samples
                'content': [
                    'The government has announced a new economic policy that will affect businesses nationwide.',
                    'A major technology company has released new software that promises to revolutionize the industry.',
                    'The local sports team has won the championship in an exciting final game.',
                    'Scientists have made a breakthrough in medical research that could lead to new treatments.',
                    'The annual entertainment industry awards ceremony celebrated the year\'s best performances.',
                ] * 20,
                'category': ['politics', 'technology', 'sports', 'health', 'entertainment'] * 20
            }
            
            df = pd.DataFrame(sample_data)
            df['combined_text'] = df['title'] + ' ' + df['content']
        else:
            df = pd.read_csv(sample_data_path)
        
        # Train classifier
        classifier_results = trainer.retrain_classifier(df)
        
        # Train topic model
        topic_results = trainer.update_topic_model(df)
        
        results = {
            'classifier': classifier_results,
            'topics': topic_results,
            'initial_training_complete': True,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info("Initial model training complete")
        return results
        
    except Exception as e:
        logger.error(f"Error in initial model training: {str(e)}")
        raise