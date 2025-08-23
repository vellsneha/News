from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from typing import List, Dict, Optional, Union
from datetime import datetime, timedelta
import pandas as pd
import asyncio
import logging

from src.utils.database import get_db, Article, ProcessingMetrics, SessionLocal
from src.data.collectors import collect_all_news
from src.data.validators import validate_and_clean_articles
from src.data.processors import process_collected_articles
from src.models.classifier import classify_articles, NewsClassifier, SentimentAnalyzer
from src.models.topic_model import perform_topic_analysis, NewsTopicModeling
from src.utils.logging_config import setup_logging, DataQualityMonitor
from config.config import settings

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="News Intelligence Platform API",
    description="Multi-modal news intelligence and analysis platform",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Pydantic models for API
from pydantic import BaseModel

class ArticleResponse(BaseModel):
    id: int
    title: str
    url: str
    source: str
    published_date: Optional[datetime]
    category: Optional[str]
    category_confidence: Optional[float]
    sentiment: Optional[str]
    sentiment_score: Optional[float]
    topics: Optional[str]

class ProcessingRequest(BaseModel):
    texts: List[str]
    include_sentiment: bool = True
    include_topics: bool = False

class ProcessingResponse(BaseModel):
    results: List[Dict]
    processing_time: float
    total_processed: int

# Global model instances (loaded on startup)
news_classifier = None
sentiment_analyzer = None
topic_model = None

@app.on_event("startup")
async def startup_event():
    """Load models on application startup"""
    global news_classifier, sentiment_analyzer, topic_model
    
    logger.info("Loading models on startup...")
    
    try:
        # Load classification model
        news_classifier = NewsClassifier()
        news_classifier.load_pretrained_model()
        logger.info("News classifier loaded")
        
        # Load sentiment analyzer
        sentiment_analyzer = SentimentAnalyzer()
        sentiment_analyzer.load_model()
        logger.info("Sentiment analyzer loaded")
        
        # Load topic model (if available)
        try:
            topic_model = NewsTopicModeling()
            # Try to load latest topic model
            import glob
            model_paths = glob.glob(f"{settings.MODEL_DIR}/bertopic_*")
            if model_paths:
                latest_model = max(model_paths, key=lambda x: os.path.getmtime(x))
                topic_model.load_model(latest_model)
                logger.info("Topic model loaded")
        except Exception as e:
            logger.warning(f"Could not load topic model: {str(e)}")
            topic_model = None
        
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the main dashboard"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>News Intelligence Dashboard</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.9.1/chart.min.js"></script>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
            .container { max-width: 1200px; margin: 0 auto; }
            .card { background: white; padding: 20px; margin: 10px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
            .header { text-align: center; color: #333; }
            .stats { display: flex; flex-wrap: wrap; gap: 20px; }
            .stat-box { flex: 1; min-width: 200px; text-align: center; }
            .stat-number { font-size: 2em; font-weight: bold; color: #007bff; }
            .chart-container { width: 100%; height: 400px; }
            .article-list { max-height: 600px; overflow-y: auto; }
            .article-item { border-bottom: 1px solid #eee; padding: 10px 0; }
            .article-title { font-weight: bold; color: #333; }
            .article-meta { color: #666; font-size: 0.9em; margin-top: 5px; }
            .refresh-btn { background: #007bff; color: white; border: none; padding: 10px 20px; border-radius: 4px; cursor: pointer; }
            .refresh-btn:hover { background: #0056b3; }
            .category-tag { padding: 2px 8px; border-radius: 12px; font-size: 0.8em; color: white; }
            .sentiment-positive { background: #28a745; }
            .sentiment-negative { background: #dc3545; }
            .sentiment-neutral { background: #6c757d; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="card">
                <h1 class="header">🗞️ News Intelligence Dashboard</h1>
                <p class="header">Real-time news analysis with ML-powered insights</p>
            </div>
            
            <div class="stats">
                <div class="card stat-box">
                    <div class="stat-number" id="total-articles">-</div>
                    <div>Total Articles</div>
                </div>
                <div class="card stat-box">
                    <div class="stat-number" id="avg-confidence">-</div>
                    <div>Avg Confidence</div>
                </div>
                <div class="card stat-box">
                    <div class="stat-number" id="processing-time">-</div>
                    <div>Avg Processing Time</div>
                </div>
                <div class="card stat-box">
                    <div class="stat-number" id="sources-count">-</div>
                    <div>Active Sources</div>
                </div>
            </div>
            
            <div style="display: flex; flex-wrap: wrap; gap: 20px;">
                <div class="card" style="flex: 1; min-width: 400px;">
                    <h3>📊 Category Distribution</h3>
                    <div class="chart-container">
                        <canvas id="categoryChart"></canvas>
                    </div>
                </div>
                
                <div class="card" style="flex: 1; min-width: 400px;">
                    <h3>😊 Sentiment Analysis</h3>
                    <div class="chart-container">
                        <canvas id="sentimentChart"></canvas>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h3>📈 Processing Metrics (Last 24h)</h3>
                <div class="chart-container">
                    <canvas id="metricsChart"></canvas>
                </div>
            </div>
            
            <div class="card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <h3>📰 Recent Articles</h3>
                    <button class="refresh-btn" onclick="refreshData()">Refresh</button>
                </div>
                <div class="article-list" id="article-list">
                    Loading...
                </div>
            </div>
        </div>
        
        <script>
            let categoryChart, sentimentChart, metricsChart;
            
            async function fetchData(endpoint) {
                try {
                    const response = await fetch(endpoint);
                    return await response.json();
                } catch (error) {
                    console.error('Error fetching data:', error);
                    return null;
                }
            }
            
            async function refreshData() {
                await Promise.all([
                    updateStats(),
                    updateCharts(),
                    updateArticles()
                ]);
            }
            
            async function updateStats() {
                const stats = await fetchData('/api/stats');
                if (stats) {
                    document.getElementById('total-articles').textContent = stats.total_articles || 0;
                    document.getElementById('avg-confidence').textContent = (stats.avg_confidence || 0).toFixed(3);
                    document.getElementById('processing-time').textContent = (stats.avg_processing_time || 0).toFixed(1) + 's';
                    document.getElementById('sources-count').textContent = stats.unique_sources || 0;
                }
            }
            
            async function updateCharts() {
                const data = await fetchData('/api/analytics');
                if (!data) return;
                
                // Category Chart
                if (categoryChart) categoryChart.destroy();
                const categoryCtx = document.getElementById('categoryChart').getContext('2d');
                categoryChart = new Chart(categoryCtx, {
                    type: 'doughnut',
                    data: {
                        labels: data.categories.map(c => c.category),
                        datasets: [{
                            data: data.categories.map(c => c.count),
                            backgroundColor: [
                                '#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0', 
                                '#9966FF', '#FF9F40', '#FF6384', '#36A2EB'
                            ]
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false
                    }
                });
                
                // Sentiment Chart
                if (sentimentChart) sentimentChart.destroy();
                const sentimentCtx = document.getElementById('sentimentChart').getContext('2d');
                sentimentChart = new Chart(sentimentCtx, {
                    type: 'bar',
                    data: {
                        labels: data.sentiment.map(s => s.sentiment),
                        datasets: [{
                            data: data.sentiment.map(s => s.count),
                            backgroundColor: ['#dc3545', '#6c757d', '#28a745']
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { display: false } }
                    }
                });
                
                // Metrics Chart
                if (metricsChart) metricsChart.destroy();
                const metricsCtx = document.getElementById('metricsChart').getContext('2d');
                metricsChart = new Chart(metricsCtx, {
                    type: 'line',
                    data: {
                        labels: data.metrics.map(m => new Date(m.timestamp).toLocaleTimeString()),
                        datasets: [{
                            label: 'Articles Processed',
                            data: data.metrics.map(m => m.articles_processed),
                            borderColor: '#007bff',
                            tension: 0.1
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false
                    }
                });
            }
            
            async function updateArticles() {
                const articles = await fetchData('/api/articles/recent');
                if (!articles) return;
                
                const articleList = document.getElementById('article-list');
                articleList.innerHTML = articles.map(article => `
                    <div class="article-item">
                        <div class="article-title">${article.title}</div>
                        <div class="article-meta">
                            <span class="category-tag" style="background: #007bff;">${article.category || 'uncategorized'}</span>
                            <span class="category-tag sentiment-${article.sentiment}">${article.sentiment || 'neutral'}</span>
                            <span>${article.source}</span> • 
                            <span>${article.published_date ? new Date(article.published_date).toLocaleDateString() : 'Unknown date'}</span>
                            ${article.category_confidence ? `• Confidence: ${(article.category_confidence * 100).toFixed(1)}%` : ''}
                        </div>
                    </div>
                `).join('');
            }
            
            // Initial load
            refreshData();
            
            // Auto-refresh every 5 minutes
            setInterval(refreshData, 5 * 60 * 1000);
        </script>
    </body>
    </html>
    """

# API Endpoints
@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": {
            "classifier": news_classifier is not None,
            "sentiment": sentiment_analyzer is not None,
            "topics": topic_model is not None
        }
    }

@app.get("/api/stats")
async def get_stats(db: Session = Depends(get_db)):
    """Get overall processing statistics"""
    try:
        monitor = DataQualityMonitor(db)
        stats = monitor.get_processing_stats(hours_back=24)
        
        # Get additional stats from articles table
        total_articles = db.query(Article).count()
        unique_sources = db.query(Article.source).distinct().count()
        processed_articles = db.query(Article).filter(Article.is_processed == True).count()
        
        return {
            **stats,
            "total_articles_db": total_articles,
            "unique_sources": unique_sources,
            "processed_articles": processed_articles,
            "processing_rate": processed_articles / total_articles if total_articles > 0 else 0
        }
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        raise HTTPException(status_code=500, detail="Error retrieving statistics")

@app.get("/api/articles/recent")
async def get_recent_articles(
    limit: int = Query(50, ge=1, le=200),
    category: Optional[str] = None,
    sentiment: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get recent articles with optional filtering"""
    try:
        query = db.query(Article).filter(Article.is_processed == True)
        
        if category:
            query = query.filter(Article.category == category)
        if sentiment:
            query = query.filter(Article.sentiment == sentiment)
        
        articles = query.order_by(Article.collected_date.desc()).limit(limit).all()
        
        return [
            {
                "id": article.id,
                "title": article.title,
                "url": article.url,
                "source": article.source,
                "published_date": article.published_date,
                "category": article.category,
                "category_confidence": article.category_confidence,
                "sentiment": article.sentiment,
                "sentiment_score": article.sentiment_score,
                "topics": article.topics
            }
            for article in articles
        ]
    except Exception as e:
        logger.error(f"Error getting recent articles: {str(e)}")
        raise HTTPException(status_code=500, detail="Error retrieving articles")

@app.get("/api/analytics")
async def get_analytics(db: Session = Depends(get_db)):
    """Get analytics data for charts"""
    try:
        from sqlalchemy import func
        
        # Category distribution
        category_stats = db.query(
            Article.category,
            func.count(Article.id).label('count')
        ).filter(
            Article.is_processed == True,
            Article.category.isnot(None)
        ).group_by(Article.category).all()
        
        # Sentiment distribution
        sentiment_stats = db.query(
            Article.sentiment,
            func.count(Article.id).label('count')
        ).filter(
            Article.is_processed == True,
            Article.sentiment.isnot(None)
        ).group_by(Article.sentiment).all()
        
        # Processing metrics over time (last 24 hours)
        cutoff_time = datetime.utcnow() - timedelta(hours=24)
        metrics = db.query(ProcessingMetrics).filter(
            ProcessingMetrics.timestamp >= cutoff_time
        ).order_by(ProcessingMetrics.timestamp).all()
        
        return {
            "categories": [{"category": stat.category, "count": stat.count} for stat in category_stats],
            "sentiment": [{"sentiment": stat.sentiment, "count": stat.count} for stat in sentiment_stats],
            "metrics": [
                {
                    "timestamp": metric.timestamp.isoformat(),
                    "articles_processed": metric.articles_processed,
                    "processing_time": metric.processing_time,
                    "avg_confidence": metric.avg_confidence
                }
                for metric in metrics
            ]
        }
    except Exception as e:
        logger.error(f"Error getting analytics: {str(e)}")
        raise HTTPException(status_code=500, detail="Error retrieving analytics")

@app.post("/api/process", response_model=ProcessingResponse)
async def process_texts(request: ProcessingRequest):
    """Process texts with ML models"""
    start_time = datetime.now()
    
    try:
        results = []
        
        if not request.texts:
            raise HTTPException(status_code=400, detail="No texts provided")
        
        # Category classification
        if news_classifier:
            classifications = news_classifier.predict(request.texts, return_probabilities=True)
        else:
            classifications = [{"predicted_category": "unknown", "confidence": 0.0} for _ in request.texts]
        
        # Sentiment analysis
        if request.include_sentiment and sentiment_analyzer:
            sentiments = sentiment_analyzer.analyze_sentiment(request.texts)
        else:
            sentiments = [{"sentiment": "neutral", "confidence": 0.0} for _ in request.texts]
        
        # Topic analysis (if requested and model available)
        topics = []
        if request.include_topics and topic_model:
            try:
                topic_ids, topic_probs = topic_model.predict_topics(request.texts)
                for topic_id, prob in zip(topic_ids, topic_probs):
                    if topic_id != -1:  # Valid topic
                        topic_words = topic_model.get_topic_words(topic_id, top_k=3)
                        topic_name = "_".join([word for word, _ in topic_words])
                    else:
                        topic_name = "uncategorized"
                    
                    topics.append({
                        "topic_id": topic_id,
                        "topic_name": topic_name,
                        "probability": prob
                    })
            except:
                topics = [{"topic_id": -1, "topic_name": "uncategorized", "probability": 0.0} for _ in request.texts]
        
        # Combine results
        for i, text in enumerate(request.texts):
            result = {
                "text": text[:200] + "..." if len(text) > 200 else text,
                "category": classifications[i]["predicted_category"],
                "category_confidence": classifications[i]["confidence"],
                "sentiment": sentiments[i]["sentiment"],
                "sentiment_confidence": sentiments[i]["confidence"]
            }
            
            if topics:
                result["topic"] = topics[i]
            
            results.append(result)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return ProcessingResponse(
            results=results,
            processing_time=processing_time,
            total_processed=len(request.texts)
        )
        
    except Exception as e:
        logger.error(f"Error processing texts: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.post("/api/collect")
async def trigger_collection(background_tasks: BackgroundTasks, hours_back: int = Query(1, ge=1, le=24)):
    """Trigger manual news collection"""
    try:
        background_tasks.add_task(run_collection_pipeline, hours_back)
        return {
            "message": "Collection pipeline started",
            "status": "running",
            "hours_back": hours_back
        }
    except Exception as e:
        logger.error(f"Error triggering collection: {str(e)}")
        raise HTTPException(status_code=500, detail="Error starting collection")

async def run_collection_pipeline(hours_back: int):
    """Background task to run the complete collection and processing pipeline"""
    logger.info(f"Starting manual collection pipeline for last {hours_back} hours")
    
    try:
        # Step 1: Collect articles
        articles = await collect_all_news(hours_back=hours_back)
        if not articles:
            logger.warning("No articles collected")
            return
        
        # Step 2: Validate and clean
        valid_articles, invalid_articles = validate_and_clean_articles(articles)
        if not valid_articles:
            logger.warning("No valid articles after cleaning")
            return
        
        # Step 3: Process articles
        df, processing_stats = process_collected_articles(valid_articles)
        
        # Step 4: Classify articles
        df_classified = classify_articles(df)
        
        # Step 5: Topic modeling
        df_with_topics = perform_topic_analysis(df_classified)
        
        # Step 6: Save to database
        db = SessionLocal()
        try:
            saved_count = 0
            for _, row in df_with_topics.iterrows():
                # Check if article exists
                existing = db.query(Article).filter(Article.url == row['url']).first()
                
                if not existing:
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
            
            db.commit()
            
            # Log metrics
            monitor = DataQualityMonitor(db)
            monitor.log_processing_metrics(
                articles_processed=saved_count,
                processing_time=processing_stats.get('processing_time', 0),
                avg_confidence=df_classified['category_confidence'].mean(),
                error_count=len(invalid_articles)
            )
            
            logger.info(f"Manual collection complete: {saved_count} articles processed and saved")
            
        finally:
            db.close()
            
    except Exception as e:
        logger.error(f"Error in collection pipeline: {str(e)}")

@app.get("/api/search")
async def search_articles(
    query: str = Query(..., min_length=1),
    limit: int = Query(20, ge=1, le=100),
    category: Optional[str] = None,
    sentiment: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Search articles by text content"""
    try:
        from sqlalchemy import or_
        
        # Build search query
        search_query = db.query(Article).filter(
            Article.is_processed == True,
            or_(
                Article.title.ilike(f"%{query}%"),
                Article.content.ilike(f"%{query}%")
            )
        )
        
        if category:
            search_query = search_query.filter(Article.category == category)
        if sentiment:
            search_query = search_query.filter(Article.sentiment == sentiment)
        
        articles = search_query.order_by(Article.collected_date.desc()).limit(limit).all()
        
        return [
            {
                "id": article.id,
                "title": article.title,
                "url": article.url,
                "source": article.source,
                "published_date": article.published_date,
                "category": article.category,
                "sentiment": article.sentiment,
                "snippet": article.content[:300] + "..." if len(article.content) > 300 else article.content
            }
            for article in articles
        ]
        
    except Exception as e:
        logger.error(f"Error searching articles: {str(e)}")
        raise HTTPException(status_code=500, detail="Search error")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)