# 🧠 AI-Powered Anki Assistant

An intelligent tool that analyzes your Anki flashcard database, creates vector embeddings, identifies knowledge clusters, and discovers missing connections in your learning materials.

## ✨ Features

- **📊 Database Analysis**: Safely clone and analyze your Anki SQLite database
- **🔗 AnkiConnect Integration**: Communicate with Anki via HTTP requests using AnkiConnect
- **🎯 Vector Embeddings**: Create semantic embeddings of your flashcard content
- **🧩 Knowledge Clustering**: Identify related groups of flashcards using advanced clustering algorithms
- **🔍 Missing Connections**: Discover gaps and potential connections in your knowledge base
- **📈 Interactive Visualization**: Web-based dashboard to explore your knowledge network
- **💡 Smart Recommendations**: Get suggestions for improving your study materials

## 🚀 Quick Start

### Prerequisites

1. **Anki** with the **AnkiConnect** add-on installed
2. **Python 3.8+**

### Installation

1. Clone or download this project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

#### Option 1: Using AnkiConnect (Recommended)
1. Start Anki and ensure AnkiConnect is running
2. Run the analysis:
   ```bash
   python main.py --web-interface
   ```

#### Option 2: Using Database File
1. Locate your Anki database file (usually `collection.anki2`)
2. Run with database path:
   ```bash
   python main.py --anki-db "path/to/collection.anki2" --web-interface
   ```

#### Option 3: Command Line Only
```bash
python main.py --anki-db "path/to/collection.anki2" --output-dir "./results"
```

## 📁 Project Structure

```
├── main.py                 # Main entry point
├── anki_connector.py       # AnkiConnect HTTP integration
├── database_manager.py     # SQLite database cloning and reading
├── vector_analyzer.py      # Vector embeddings and similarity analysis
├── knowledge_clusterer.py  # Clustering and connection analysis
├── web_interface.py        # Interactive web dashboard
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🔧 Configuration

### Command Line Options

- `--anki-db`: Path to Anki database file (auto-detected if not provided)
- `--output-dir`: Directory for analysis results (default: `./output`)
- `--web-interface`: Launch interactive web interface
- `--cluster-only`: Perform only clustering analysis

### Environment Variables

Create a `.env` file for configuration:
```env
ANKI_CONNECT_HOST=localhost
ANKI_CONNECT_PORT=8765
EMBEDDING_MODEL=all-MiniLM-L6-v2
CACHE_DIR=./cache
```

## 📊 Analysis Output

The tool generates several types of analysis:

### 1. Cluster Analysis (`cluster_analysis.json`)
- Identified knowledge clusters
- Cluster characteristics and topics
- Deck and tag distributions

### 2. Missing Connections (`missing_connections.json`)
- Isolated clusters
- Bridge opportunities
- Knowledge gaps
- Connection recommendations

### 3. Summary Report (`analysis_report.md`)
- Human-readable analysis summary
- Top clusters by size
- Key recommendations

### 4. Embeddings Data (`embeddings_and_labels.pkl`)
- Vector embeddings for all flashcards
- Cluster labels
- Metadata for further analysis

## 🌐 Web Interface

The interactive web dashboard provides:

- **📊 Overview**: Statistics and distributions
- **🎯 Clusters**: 2D visualization of knowledge clusters
- **🔗 Connections**: Network graph of cluster relationships
- **💡 Recommendations**: Suggestions for improvement
- **🔍 Search**: Find similar flashcards

Access at: `http://localhost:8050` (default)

## 🧪 Advanced Usage

### Custom Clustering

```python
from knowledge_clusterer import KnowledgeClusterer
from vector_analyzer import VectorAnalyzer

# Create embeddings
analyzer = VectorAnalyzer(model_name="all-mpnet-base-v2")
embeddings = analyzer.create_embeddings(flashcards)

# Custom clustering
clusterer = KnowledgeClusterer(min_cluster_size=10, eps=0.2)
clusters = clusterer.analyze_clusters(embeddings, flashcards, method="hdbscan")
```

### Similarity Search

```python
# Find similar flashcards
similar = analyzer.find_similar_flashcards("machine learning", k=10)
for result in similar:
    print(f"Similarity: {result['similarity']:.3f} - {result['content'][:100]}")
```

### Knowledge Graph Analysis

```python
# Build knowledge graph
graph = clusterer._build_knowledge_graph()
print(f"Found {len(graph['nodes'])} clusters with {len(graph['edges'])} connections")
```

## 🔒 Privacy & Safety

- **Safe Database Access**: Creates read-only clones of your Anki database
- **Local Processing**: All analysis happens on your machine
- **No Data Upload**: Your flashcards never leave your computer
- **Temporary Files**: Automatically cleans up temporary database copies

## 🛠️ Troubleshooting

### Common Issues

1. **AnkiConnect not responding**
   - Ensure Anki is running
   - Check AnkiConnect add-on is installed and enabled
   - Verify port 8765 is not blocked

2. **Database not found**
   - Provide explicit path with `--anki-db`
   - Check file permissions
   - Ensure Anki is closed when using direct database access

3. **Memory issues with large collections**
   - Use `--cluster-only` for analysis without web interface
   - Reduce embedding model size in configuration
   - Process in batches for very large collections (>50k cards)

### Performance Tips

- **Caching**: Embeddings are cached automatically for faster subsequent runs
- **Model Selection**: Use smaller models (`all-MiniLM-L6-v2`) for speed, larger models (`all-mpnet-base-v2`) for accuracy
- **Batch Processing**: Large collections are processed in batches automatically

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- Additional clustering algorithms
- More sophisticated topic extraction
- Enhanced visualization options
- Export capabilities
- Integration with other spaced repetition systems

## 📄 License

This project is open source. Feel free to use, modify, and distribute.

## 🙏 Acknowledgments

- **Anki**: Amazing spaced repetition software
- **AnkiConnect**: Essential add-on for programmatic access
- **Sentence Transformers**: Excellent embedding models
- **Plotly/Dash**: Beautiful interactive visualizations
- **scikit-learn**: Robust machine learning tools

---

**Happy Learning! 🎓**

*Discover the hidden connections in your knowledge and optimize your learning journey.*