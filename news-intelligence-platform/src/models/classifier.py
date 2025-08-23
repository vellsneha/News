import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    RobertaTokenizer, RobertaForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from datasets import Dataset
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from typing import List, Dict, Tuple, Optional
import json
import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class NewsClassifier:
    def __init__(self, model_name: str = "roberta-base", num_labels: int = 8):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # News categories
        self.categories = [
            'politics', 'business', 'technology', 'sports', 
            'entertainment', 'health', 'science', 'world'
        ]
        
        self.tokenizer = None
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        
    def load_pretrained_model(self):
        """Load pre-trained RoBERTa model"""
        try:
            self.tokenizer = RobertaTokenizer.from_pretrained(self.model_name)
            self.model = RobertaForSequenceClassification.from_pretrained(
                self.model_name, 
                num_labels=self.num_labels
            )
            self.model.to(self.device)
            logger.info(f"Loaded pre-trained model: {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def prepare_training_data(self, df: pd.DataFrame, text_column: str = 'combined_text') -> Dataset:
        """Prepare training data from DataFrame"""
        
        # Create synthetic labels for demonstration (in production, you'd have labeled data)
        labels = self._generate_synthetic_labels(df)
        
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Tokenize texts
        texts = df[text_column].tolist()
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Create dataset
        dataset = Dataset.from_dict({
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'labels': encoded_labels
        })
        
        return dataset
    
    def _generate_synthetic_labels(self, df: pd.DataFrame) -> List[str]:
        """Generate synthetic labels based on keywords (for demonstration)"""
        labels = []
        
        # Define keyword patterns for each category
        patterns = {
            'politics': ['government', 'election', 'policy', 'president', 'congress', 'vote'],
            'business': ['company', 'market', 'economy', 'financial', 'stock', 'revenue'],
            'technology': ['tech', 'software', 'digital', 'internet', 'app', 'data'],
            'sports': ['game', 'team', 'player', 'match', 'championship', 'league'],
            'entertainment': ['movie', 'music', 'celebrity', 'show', 'actor', 'film'],
            'health': ['health', 'medical', 'doctor', 'disease', 'treatment', 'hospital'],
            'science': ['research', 'study', 'discovery', 'scientist', 'experiment'],
            'world': ['international', 'country', 'global', 'nation', 'foreign']
        }
        
        for _, row in df.iterrows():
            text = (row.get('title', '') + ' ' + row.get('content', '')).lower()
            
            # Count keyword matches for each category
            category_scores = {}
            for category, keywords in patterns.items():
                score = sum(1 for keyword in keywords if keyword in text)
                category_scores[category] = score
            
            # Assign category with highest score, default to 'world'
            if max(category_scores.values()) > 0:
                predicted_category = max(category_scores, key=category_scores.get)
            else:
                predicted_category = 'world'
            
            labels.append(predicted_category)
        
        return labels
    
    def train_model(self, train_dataset: Dataset, eval_dataset: Dataset = None, 
                   epochs: int = 3, batch_size: int = 16):
        """Fine-tune the model"""
        if not self.model:
            self.load_pretrained_model()
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir='./data/models/roberta_classifier',
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=100,
            evaluation_strategy="epoch" if eval_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if eval_dataset else False,
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )
        
        # Train
        logger.info("Starting model training...")
        trainer.train()
        
        # Save model
        model_path = f"./data/models/roberta_news_classifier_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        trainer.save_model(model_path)
        self.tokenizer.save_pretrained(model_path)
        
        # Save label encoder
        import joblib
        joblib.dump(self.label_encoder, f"{model_path}/label_encoder.pkl")
        
        self.is_trained = True
        logger.info(f"Model training complete. Saved to: {model_path}")
        
        return trainer
    
    def compute_metrics(self, eval_pred):
        """Compute evaluation metrics"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        return {
            'accuracy': accuracy_score(labels, predictions),
            'f1': f1_score(labels, predictions, average='weighted')
        }
    
    def predict(self, texts: List[str], return_probabilities: bool = False) -> List[Dict]:
        """Make predictions on new texts"""
        if not self.model:
            raise ValueError("Model not loaded. Call load_pretrained_model() first.")
        
        results = []
        
        # Process in batches to avoid memory issues
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # Process results
            for j, text in enumerate(batch_texts):
                probs = predictions[j].cpu().numpy()
                predicted_class = np.argmax(probs)
                
                result = {
                    'text': text[:100] + "..." if len(text) > 100 else text,
                    'predicted_category': self.label_encoder.inverse_transform([predicted_class])[0],
                    'confidence': float(probs[predicted_class])
                }
                
                if return_probabilities:
                    result['all_probabilities'] = {
                        category: float(prob) 
                        for category, prob in zip(self.categories, probs)
                    }
                
                results.append(result)
        
        return results

class SentimentAnalyzer:
    def __init__(self):
        self.model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_model(self):
        """Load pre-trained sentiment analysis model"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            logger.info("Loaded sentiment analysis model")
        except Exception as e:
            logger.error(f"Error loading sentiment model: {str(e)}")
            raise
    
    def analyze_sentiment(self, texts: List[str]) -> List[Dict]:
        """Analyze sentiment of texts"""
        if not self.model:
            self.load_model()
        
        results = []
        labels = ['negative', 'neutral', 'positive']
        
        # Process in batches
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # Process results
            for j, text in enumerate(batch_texts):
                probs = predictions[j].cpu().numpy()
                predicted_class = np.argmax(probs)
                
                results.append({
                    'text': text[:100] + "..." if len(text) > 100 else text,
                    'sentiment': labels[predicted_class],
                    'confidence': float(probs[predicted_class]),
                    'scores': {
                        label: float(prob) 
                        for label, prob in zip(labels, probs)
                    }
                })
        
        return results

def classify_articles(df: pd.DataFrame) -> pd.DataFrame:
    """Main function to classify articles with category and sentiment"""
    logger.info(f"Starting classification for {len(df)} articles")
    
    # Initialize models
    classifier = NewsClassifier()
    classifier.load_pretrained_model()
    
    sentiment_analyzer = SentimentAnalyzer()
    sentiment_analyzer.load_model()
    
    # For demonstration, we'll use the pre-trained model without fine-tuning
    # In production, you'd fine-tune on labeled news data
    
    # Get texts for classification
    texts = df['combined_text'].tolist()
    
    # Category classification
    logger.info("Performing category classification...")
    category_results = classifier.predict(texts, return_probabilities=True)
    
    # Sentiment analysis
    logger.info("Performing sentiment analysis...")
    sentiment_results = sentiment_analyzer.analyze_sentiment(texts)
    
    # Add results to dataframe
    df_classified = df.copy()
    
    for i, (cat_result, sent_result) in enumerate(zip(category_results, sentiment_results)):
        df_classified.loc[i, 'category'] = cat_result['predicted_category']
        df_classified.loc[i, 'category_confidence'] = cat_result['confidence']
        df_classified.loc[i, 'sentiment'] = sent_result['sentiment']
        df_classified.loc[i, 'sentiment_score'] = sent_result['confidence']
    
    logger.info("Classification complete")
    return df_classified