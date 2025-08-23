import re
import pandas as pd
from typing import List, Dict, Optional, Tuple
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from datetime import datetime
import logging

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

logger = logging.getLogger(__name__)

class TextPreprocessor:
    def __init__(self, language='english'):
        self.language = language
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()
        
        # Add custom stop words for news
        self.custom_stop_words = {
            'said', 'says', 'according', 'also', 'would', 'could', 'one', 
            'two', 'first', 'last', 'new', 'old', 'year', 'years', 'time',
            'people', 'person', 'way', 'day', 'today', 'yesterday'
        }
        self.stop_words.update(self.custom_stop_words)
    
    def preprocess_text(self, text: str, 
                       remove_stopwords: bool = True,
                       lemmatize: bool = True,
                       min_word_length: int = 2) -> str:
        """Comprehensive text preprocessing"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace and newlines
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep important punctuation
        text = re.sub(r'[^a-zA-Z\s\.]', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Filter tokens
        processed_tokens = []
        for token in tokens:
            # Skip short tokens
            if len(token) < min_word_length:
                continue
            
            # Skip stop words
            if remove_stopwords and token in self.stop_words:
                continue
            
            # Lemmatize
            if lemmatize:
                token = self.lemmatizer.lemmatize(token)
            
            processed_tokens.append(token)
        
        return ' '.join(processed_tokens)
    
    def extract_features(self, texts: List[str]) -> Dict:
        """Extract various features from texts"""
        features = []
        
        for text in texts:
            if not text:
                features.append({
                    'word_count': 0,
                    'sentence_count': 0,
                    'avg_sentence_length': 0,
                    'character_count': 0,
                    'avg_word_length': 0
                })
                continue
            
            # Basic counts
            words = word_tokenize(text)
            sentences = sent_tokenize(text)
            
            feature_dict = {
                'word_count': len(words),
                'sentence_count': len(sentences),
                'avg_sentence_length': len(words) / len(sentences) if sentences else 0,
                'character_count': len(text),
                'avg_word_length': np.mean([len(word) for word in words]) if words else 0
            }
            
            features.append(feature_dict)
        
        return features

class NewsDataProcessor:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.tfidf_vectorizer = None
        
    def process_articles_batch(self, articles: List[Dict]) -> pd.DataFrame:
        """Process a batch of articles into a structured DataFrame"""
        processed_data = []
        
        for article in articles:
            # Preprocess text fields
            processed_title = self.preprocessor.preprocess_text(article.get('title', ''))
            processed_content = self.preprocessor.preprocess_text(article.get('content', ''))
            processed_summary = self.preprocessor.preprocess_text(article.get('summary', ''))
            
            # Combine all text for analysis
            combined_text = f"{processed_title} {processed_summary} {processed_content}"
            
            # Extract features
            features = self.preprocessor.extract_features([combined_text])[0]
            
            # Create processed record
            processed_record = {
                'title': article.get('title', ''),
                'content': article.get('content', ''),
                'url': article.get('url', ''),
                'source': article.get('source', ''),
                'published_date': article.get('published_date'),
                'processed_title': processed_title,
                'processed_content': processed_content,
                'processed_summary': processed_summary,
                'combined_text': combined_text,
                'word_count': features['word_count'],
                'sentence_count': features['sentence_count'],
                'avg_sentence_length': features['avg_sentence_length'],
                'character_count': features['character_count'],
                'processing_timestamp': datetime.utcnow()
            }
            
            processed_data.append(processed_record)
        
        df = pd.DataFrame(processed_data)
        logger.info(f"Processed {len(df)} articles into DataFrame")
        
        return df
    
    def create_tfidf_features(self, texts: List[str], 
                             max_features: int = 5000,
                             ngram_range: Tuple[int, int] = (1, 2)) -> np.ndarray:
        """Create TF-IDF features for texts"""
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                stop_words='english',
                min_df=2,
                max_df=0.95
            )
            
            # Fit and transform
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        else:
            # Transform only
            tfidf_matrix = self.tfidf_vectorizer.transform(texts)
        
        return tfidf_matrix.toarray()
    
    def get_feature_names(self) -> List[str]:
        """Get TF-IDF feature names"""
        if self.tfidf_vectorizer:
            return self.tfidf_vectorizer.get_feature_names_out().tolist()
        return []

def process_collected_articles(articles: List[Dict]) -> Tuple[pd.DataFrame, Dict]:
    """Main processing function for collected articles"""
    start_time = datetime.utcnow()
    
    try:
        processor = NewsDataProcessor()
        
        # Process articles into DataFrame
        df = processor.process_articles_batch(articles)
        
        # Create TF-IDF features for content
        if len(df) > 0:
            tfidf_features = processor.create_tfidf_features(df['combined_text'].tolist())
            
            # Add basic statistics
            processing_stats = {
                'total_articles': len(df),
                'avg_word_count': df['word_count'].mean(),
                'avg_sentence_count': df['sentence_count'].mean(),
                'unique_sources': df['source'].nunique(),
                'processing_time': (datetime.utcnow() - start_time).total_seconds(),
                'tfidf_features_shape': tfidf_features.shape
            }
        else:
            processing_stats = {
                'total_articles': 0,
                'processing_time': (datetime.utcnow() - start_time).total_seconds(),
                'tfidf_features_shape': (0, 0)
            }
        
        logger.info(f"Article processing complete: {processing_stats}")
        return df, processing_stats
        
    except Exception as e:
        logger.error(f"Error processing articles: {str(e)}")
        raise