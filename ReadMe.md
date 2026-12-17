### Content-Based Research Paper Recommendations

The application provides a content-based recommendation
system that discovers semantically similar research papers.

Features:

- Precomputed 384-dimensional document embeddings
- Sentence Transformer embeddings
- Cosine similarity-based ranking
- Same-category recommendations
- Cross-category research discovery
- Interactive paper selection
- Integration with the paper exploration dashboard
- CSV export of recommendations
- Automated testing with pytest

The recommendation engine reuses existing document
embeddings without additional model training or external
API calls.

### Hybrid Research Paper Search

The application combines lexical and semantic
information retrieval to discover relevant
scientific research papers.

#### Search methods

- Lexical search using TF-IDF
- Semantic search using Sentence Transformers
- Hybrid search using weighted score fusion

#### Features

- Adjustable semantic and lexical search weights
- Min-max score normalization
- Category-based filtering
- Interactive score comparison charts
- Search latency measurement
- CSV export
- Integration with paper recommendations
- Automated testing

#### Generate search indexes

python src/generate_embeddings.py

python src/generate_tfidf.py

#### Run hybrid search

python -m src.hybrid_search

#### Run the application

python -m streamlit run app/app.py

#### Run automated tests

python -m pytest tests/ -v