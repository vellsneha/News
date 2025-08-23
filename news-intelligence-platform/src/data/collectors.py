import feedparser
import requests
import asyncio
import aiohttp
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from newspaper import Article as NewsArticle
from bs4 import BeautifulSoup
import logging
from config.config import settings

logger = logging.getLogger(__name__)

class NewsCollector:
    def __init__(self):
        self.session = None
        self.collected_urls = set()
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

class RSSCollector(NewsCollector):
    RSS_FEEDS = [
        "http://feeds.bbci.co.uk/news/rss.xml",
        "http://rss.cnn.com/rss/edition.rss",
        "https://feeds.reuters.com/reuters/topNews",
        "https://feeds.npr.org/1001/rss.xml",
        "https://feeds.washingtonpost.com/rss/national",
    ]
    
    def collect_articles(self, hours_back: int = 24) -> List[Dict]:
        """Collect articles from RSS feeds"""
        articles = []
        cutoff_time = datetime.now() - timedelta(hours=hours_back)
        
        for feed_url in self.RSS_FEEDS:
            try:
                feed = feedparser.parse(feed_url)
                logger.info(f"Processing RSS feed: {feed_url}")
                
                for entry in feed.entries:
                    # Parse publication date
                    pub_date = None
                    if hasattr(entry, 'published_parsed') and entry.published_parsed:
                        pub_date = datetime(*entry.published_parsed[:6])
                    
                    # Skip old articles
                    if pub_date and pub_date < cutoff_time:
                        continue
                    
                    # Skip duplicates
                    if entry.link in self.collected_urls:
                        continue
                    
                    self.collected_urls.add(entry.link)
                    
                    # Extract full content
                    content = self._extract_article_content(entry.link)
                    
                    article_data = {
                        'title': entry.title,
                        'url': entry.link,
                        'content': content,
                        'source': feed.feed.title if hasattr(feed, 'feed') else 'RSS',
                        'published_date': pub_date,
                        'summary': getattr(entry, 'summary', ''),
                    }
                    
                    articles.append(article_data)
                    
            except Exception as e:
                logger.error(f"Error processing RSS feed {feed_url}: {str(e)}")
                continue
        
        return articles
    
    def _extract_article_content(self, url: str) -> str:
        """Extract full article content using newspaper3k"""
        try:
            article = NewsArticle(url)
            article.download()
            article.parse()
            return article.text
        except:
            # Fallback to basic scraping
            try:
                response = requests.get(url, timeout=10)
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Get text and clean it
                text = soup.get_text()
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = ' '.join(chunk for chunk in chunks if chunk)
                
                return text[:5000]  # Limit content length
            except:
                return ""

class NewsAPICollector(NewsCollector):
    def __init__(self):
        super().__init__()
        self.api_key = settings.NEWSAPI_KEY
        self.base_url = "https://newsapi.org/v2"
    
    async def collect_articles(self, query: str = "", hours_back: int = 24) -> List[Dict]:
        """Collect articles from NewsAPI"""
        if not self.api_key:
            logger.warning("NewsAPI key not provided")
            return []
        
        articles = []
        from_date = (datetime.now() - timedelta(hours=hours_back)).isoformat()
        
        params = {
            'apiKey': self.api_key,
            'from': from_date,
            'sortBy': 'publishedAt',
            'language': 'en',
            'pageSize': 100,
        }
        
        if query:
            params['q'] = query
        else:
            params['sources'] = 'bbc-news,cnn,reuters,the-guardian-uk,associated-press'
        
        try:
            async with self.session.get(f"{self.base_url}/everything", params=params) as response:
                data = await response.json()
                
                if data.get('status') == 'ok':
                    for article in data.get('articles', []):
                        if article['url'] not in self.collected_urls:
                            self.collected_urls.add(article['url'])
                            
                            # Parse date
                            pub_date = None
                            if article.get('publishedAt'):
                                pub_date = datetime.fromisoformat(
                                    article['publishedAt'].replace('Z', '+00:00')
                                ).replace(tzinfo=None)
                            
                            articles.append({
                                'title': article['title'],
                                'url': article['url'],
                                'content': article.get('content', ''),
                                'source': article['source']['name'],
                                'published_date': pub_date,
                                'summary': article.get('description', ''),
                            })
                else:
                    logger.error(f"NewsAPI error: {data.get('message', 'Unknown error')}")
                    
        except Exception as e:
            logger.error(f"Error collecting from NewsAPI: {str(e)}")
        
        return articles

class GuardianAPICollector(NewsCollector):
    def __init__(self):
        super().__init__()
        self.api_key = settings.GUARDIAN_API_KEY
        self.base_url = "https://content.guardianapis.com"
    
    async def collect_articles(self, hours_back: int = 24) -> List[Dict]:
        """Collect articles from Guardian API"""
        if not self.api_key:
            logger.warning("Guardian API key not provided")
            return []
        
        articles = []
        from_date = (datetime.now() - timedelta(hours=hours_back)).strftime('%Y-%m-%d')
        
        params = {
            'api-key': self.api_key,
            'from-date': from_date,
            'show-fields': 'bodyText,headline,standfirst',
            'page-size': 200,
            'order-by': 'newest'
        }
        
        try:
            async with self.session.get(f"{self.base_url}/search", params=params) as response:
                data = await response.json()
                
                if data.get('response', {}).get('status') == 'ok':
                    for article in data['response'].get('results', []):
                        if article['webUrl'] not in self.collected_urls:
                            self.collected_urls.add(article['webUrl'])
                            
                            # Parse date
                            pub_date = None
                            if article.get('webPublicationDate'):
                                pub_date = datetime.fromisoformat(
                                    article['webPublicationDate'].replace('Z', '+00:00')
                                ).replace(tzinfo=None)
                            
                            fields = article.get('fields', {})
                            articles.append({
                                'title': fields.get('headline', article.get('webTitle', '')),
                                'url': article['webUrl'],
                                'content': fields.get('bodyText', ''),
                                'source': 'The Guardian',
                                'published_date': pub_date,
                                'summary': fields.get('standfirst', ''),
                            })
                else:
                    logger.error(f"Guardian API error: {data}")
                    
        except Exception as e:
            logger.error(f"Error collecting from Guardian API: {str(e)}")
        
        return articles

async def collect_all_news(hours_back: int = 24) -> List[Dict]:
    """Collect news from all sources"""
    all_articles = []
    
    # RSS Collection (synchronous)
    rss_collector = RSSCollector()
    rss_articles = rss_collector.collect_articles(hours_back)
    all_articles.extend(rss_articles)
    logger.info(f"Collected {len(rss_articles)} articles from RSS")
    
    # API Collections (asynchronous)
    async with NewsAPICollector() as newsapi_collector:
        newsapi_articles = await newsapi_collector.collect_articles(hours_back=hours_back)
        all_articles.extend(newsapi_articles)
        logger.info(f"Collected {len(newsapi_articles)} articles from NewsAPI")
    
    async with GuardianAPICollector() as guardian_collector:
        guardian_articles = await guardian_collector.collect_articles(hours_back)
        all_articles.extend(guardian_articles)
        logger.info(f"Collected {len(guardian_articles)} articles from Guardian")
    
    # Remove duplicates based on URL
    seen_urls = set()
    unique_articles = []
    for article in all_articles:
        if article['url'] not in seen_urls:
            seen_urls.add(article['url'])
            unique_articles.append(article)
    
    logger.info(f"Total unique articles collected: {len(unique_articles)}")
    return unique_articles