from typing import Dict, List, Optional, Tuple
import re
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class ArticleValidator:
    def __init__(self):
        self.min_content_length = 100
        self.max_content_length = 50000
        self.min_title_length = 10
        self.max_title_length = 500
        
    def validate_article(self, article: Dict) -> Tuple[bool, List[str]]:
        """Validate a single article and return (is_valid, errors)"""
        errors = []
        
        # Required fields
        required_fields = ['title', 'content', 'url', 'source']
        for field in required_fields:
            if not article.get(field):
                errors.append(f"Missing required field: {field}")
        
        # Title validation
        title = article.get('title', '')
        if len(title) < self.min_title_length:
            errors.append(f"Title too short: {len(title)} characters")
        elif len(title) > self.max_title_length:
            errors.append(f"Title too long: {len(title)} characters")
        
        # Content validation
        content = article.get('content', '')
        if len(content) < self.min_content_length:
            errors.append(f"Content too short: {len(content)} characters")
        elif len(content) > self.max_content_length:
            errors.append(f"Content too long: {len(content)} characters")
        
        # URL validation
        url = article.get('url', '')
        if url and not self._is_valid_url(url):
            errors.append("Invalid URL format")
        
        # Date validation
        pub_date = article.get('published_date')
        if pub_date and not isinstance(pub_date, datetime):
            errors.append("Invalid published_date format")
        
        return len(errors) == 0, errors
    
    def _is_valid_url(self, url: str) -> bool:
        """Check if URL format is valid"""
        url_pattern = re.compile(
            r'^https?://'  # http:// or https://
            r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain...
            r'localhost|'  # localhost...
            r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
            r'(?::\d+)?'  # optional port
            r'(?:/?|[/?]\S+)$', re.IGNORECASE)
        return url_pattern.match(url) is not None
    
    def clean_article(self, article: Dict) -> Dict:
        """Clean and normalize article data"""
        cleaned = article.copy()
        
        # Clean title
        if 'title' in cleaned:
            cleaned['title'] = self._clean_text(cleaned['title'])
        
        # Clean content
        if 'content' in cleaned:
            cleaned['content'] = self._clean_text(cleaned['content'])
        
        # Clean summary
        if 'summary' in cleaned:
            cleaned['summary'] = self._clean_text(cleaned['summary'])
        
        # Normalize source name
        if 'source' in cleaned:
            cleaned['source'] = cleaned['source'].strip()
        
        return cleaned
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\"\']+', '', text)
        
        # Remove URLs from text
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        return text.strip()

def validate_and_clean_articles(articles: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Validate and clean a list of articles"""
    validator = ArticleValidator()
    valid_articles = []
    invalid_articles = []
    
    for i, article in enumerate(articles):
        try:
            # Validate
            is_valid, errors = validator.validate_article(article)
            
            if is_valid:
                # Clean and add to valid list
                cleaned_article = validator.clean_article(article)
                valid_articles.append(cleaned_article)
            else:
                # Add to invalid list with errors
                article['validation_errors'] = errors
                invalid_articles.append(article)
                logger.warning(f"Article {i} failed validation: {errors}")
                
        except Exception as e:
            logger.error(f"Error processing article {i}: {str(e)}")
            article['validation_errors'] = [f"Processing error: {str(e)}"]
            invalid_articles.append(article)
    
    logger.info(f"Validation complete: {len(valid_articles)} valid, {len(invalid_articles)} invalid")
    return valid_articles, invalid_articles