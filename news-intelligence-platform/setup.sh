#!/bin/bash

echo "🚀 Setting up News Intelligence Platform..."

# Create project directories
mkdir -p data/{raw,processed,models}
mkdir -p logs
mkdir -p src/{data,models,pipeline,api,utils}
mkdir -p config

# Create .env file
cat > .env << EOF
# API Keys (add your actual keys)
NEWSAPI_KEY=your_newsapi_key_here
GUARDIAN_API_KEY=your_guardian_api_key_here

# Database
DATABASE_URL=postgresql://airflow:airflow@postgres:5432/news_intelligence

# Model Settings
MODEL_DIR=data/models
BATCH_SIZE=32
MAX_LENGTH=512

# Processing
MAX_ARTICLES_PER_BATCH=1000
PROCESSING_INTERVAL_HOURS=1
EOF

echo "📁 Project structure created"

# Build and start services
echo "🐳 Starting Docker services..."
docker-compose up -d

# Wait for services to be ready
echo "⏳ Waiting for services to initialize..."
sleep 30

# Initialize database
echo "🗄️ Initializing database..."
docker-compose exec api python -c "
from src.utils.database import Base, engine
Base.metadata.create_all(bind=engine)
print('Database initialized successfully')
"

# Train initial models
echo "🤖 Training initial models..."
docker-compose exec api python -c "
from src.models.trainer import train_initial_models
results = train_initial_models()
print('Initial model training complete:', results)
"

echo "✅ Setup complete!"
echo ""
echo "🌐 Access points:"
echo "  - Dashboard: http://localhost:8000"
echo "  - API Docs: http://localhost:8000/docs"
echo "  - Airflow: http://localhost:8080 (admin/admin)"
echo "  - Database: localhost:5432"
echo ""
echo "🔧 To trigger manual collection:"
echo "  curl -X POST http://localhost:8000/api/collect"