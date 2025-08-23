from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import json
import pickle
import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class NewsTopicModeling:
    def __init__(self, 
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 min_topic_size: int = 10,
                 nr_topics: Optional[int] = None):
        
        self.embedding_model_name = embedding_model_name
        self.min_topic_size = min_topic_size
        self.nr_topics = nr_topics
        
        # Initialize components
        self.sentence_model = SentenceTransformer(embedding_model_name)
        self.umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine')
        self.hdbscan_model = HDBSCAN(min_cluster_size=min_topic_size, metric='euclidean', 
                                    cluster_selection_method='eom', prediction_data=True)
        
        # Vectorizer for topic representation
        self.vectorizer_model = CountVectorizer(ngram_range=(1, 2), stop_words="english")
        
        # BERTopic model
        self.topic_model = BERTopic(
            embedding_model=self.sentence_model,
            umap_model=self.umap_model,
            hdbscan_model=self.hdbscan_model,
            vectorizer_model=self.vectorizer_model,
            calculate_probabilities=True,
            verbose=True
        )
        
        self.is_fitted = False
        self.topic_info = None
    
    def fit_topics(self, texts: List[str]) -> Tuple[List[int], List[float]]:
        """Fit topic model on texts"""
        logger.info(f"Fitting topic model on {len(texts)} documents...")
        
        try:
            # Fit the model
            topics, probabilities = self.topic_model.fit_transform(texts)
            
            # Get topic information
            self.topic_info = self.topic_model.get_topic_info()
            self.is_fitted = True
            
            logger.info(f"Topic modeling complete. Found {len(self.topic_info)} topics")
            logger.info(f"Topics: {self.topic_info['Topic'].tolist()}")
            
            return topics, probabilities
            
        except Exception as e:
            logger.error(f"Error in topic modeling: {str(e)}")
            raise
    
    def predict_topics(self, texts: List[str]) -> Tuple[List[int], List[float]]:
        """Predict topics for new texts"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_topics() first.")
        
        topics, probabilities = self.topic_model.transform(texts)
        return topics, probabilities
    
    def get_topic_info(self) -> pd.DataFrame:
        """Get information about discovered topics"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_topics() first.")
        
        return self.topic_info
    
    def get_topic_words(self, topic_id: int, top_k: int = 10) -> List[Tuple[str, float]]:
        """Get top words for a specific topic"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_topics() first.")
        
        return self.topic_model.get_topic(topic_id)[:top_k]
    
    def get_topics_over_time(self, texts: List[str], timestamps: List[datetime]) -> pd.DataFrame:
        """Analyze how topics change over time"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_topics() first.")
        
        # Convert timestamps to strings for BERTopic
        timestamp_strings = [ts.strftime('%Y-%m-%d') for ts in timestamps]
        
        topics_over_time = self.topic_model.topics_over_time(texts, timestamp_strings)
        return topics_over_time
    
    def visualize_topics(self) -> dict:
        """Generate topic visualizations"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_topics() first.")
        
        visualizations = {}
        
        try:
            # Topic visualization
            visualizations['topic_plot'] = self.topic_model.visualize_topics()
            
            # Hierarchical clustering
            visualizations['hierarchy'] = self.topic_model.visualize_hierarchy()
            
            # Heatmap
            visualizations['heatmap'] = self.topic_model.visualize_heatmap()
            
        except Exception as e:
            logger.warning(f"Error creating visualizations: {str(e)}")
        
        return visualizations
    
    def save_model(self, path: str):
        """Save the trained model"""
        os.makedirs(path, exist_ok=True)
        
        # Save BERTopic model
        self.topic_model.save(os.path.join(path, "bertopic_model"))
        
        # Save additional info
        model_info = {
            'embedding_model_name': self.embedding_model_name,
            'min_topic_size': self.min_topic_size,
            'nr_topics': self.nr_topics,
            'is_fitted': self.is_fitted,
            'created_at': datetime.now().isoformat()
        }
        
        with open(os.path.join(path, "model_info.json"), 'w') as f:
            json.dump(model_info, f, indent=2)
        
        # Save topic info if available
        if self.topic_info is not None:
            self.topic_info.to_csv(os.path.join(path, "topic_info.csv"), index=False)
        
        logger.info(f"Model saved to: {path}")
    
    def load_model(self, path: str):
        """Load a trained model"""
        # Load BERTopic model
        self.topic_model = BERTopic.load(os.path.join(path, "bertopic_model"))
        
        # Load model info
        with open(os.path.join(path, "model_info.json"), 'r') as f:
            model_info = json.load(f)
        
        self.embedding_model_name = model_info['embedding_model_name']
        self.min_topic_size = model_info['min_topic_size']
        self.nr_topics = model_info.get('nr_topics')
        self.is_fitted = model_info['is_fitted']
        
        # Load topic info if exists
        topic_info_path = os.path.join(path, "topic_info.csv")
        if os.path.exists(topic_info_path):
            self.topic_info = pd.read_csv(topic_info_path)
        
        logger.info(f"Model loaded from: {path}")

def perform_topic_analysis(df: pd.DataFrame, 
                          text_column: str = 'combined_text',
                          save_model: bool = True) -> pd.DataFrame:
    """Perform topic analysis on articles"""
    logger.info(f"Starting topic analysis for {len(df)} articles")
    
    # Initialize topic model
    topic_analyzer = NewsTopicModeling()
    
    # Get texts
    texts = df[text_column].tolist()
    
    # Fit topics
    topics, probabilities = topic_analyzer.fit_topics(texts)
    
    # Add results to dataframe
    df_with_topics = df.copy()
    df_with_topics['topic'] = topics
    df_with_topics['topic_probability'] = probabilities
    
    # Add topic information
    topic_info = topic_analyzer.get_topic_info()
    topic_names = {}
    
    for _, row in topic_info.iterrows():
        topic_id = row['Topic']
        # Create topic name from top words
        words = topic_analyzer.get_topic_words(topic_id, top_k=3)
        topic_name = "_".join([word for word, _ in words]) if words else f"topic_{topic_id}"
        topic_names[topic_id] = topic_name
    
    df_with_topics['topic_name'] = df_with_topics['topic'].map(topic_names)
    
    # Save model if requested
    if save_model:
        model_path = f"./data/models/bertopic_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        topic_analyzer.save_model(model_path)
    
    logger.info("Topic analysis complete")
    
    # Log topic summary
    for topic_id in topic_info['Topic'].head(5):  # Top 5 topics
        words = topic_analyzer.get_topic_words(topic_id, top_k=5)
        word_str = ", ".join([f"{word}({score:.2f})" for word, score in words])
        count = len(df_with_topics[df_with_topics['topic'] == topic_id])
        logger.info(f"Topic {topic_id} ({count} articles): {word_str}")
    
    return df_with_topics