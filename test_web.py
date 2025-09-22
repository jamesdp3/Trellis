#!/usr/bin/env python3
"""
Test script to run web interface with demo data only
"""

import logging
from pathlib import Path
from demo_data import generate_demo_flashcards
from vector_analyzer import VectorAnalyzer
from knowledge_clusterer import KnowledgeClusterer
from web_interface import WebInterface

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('anki_assistant.log'),
            logging.StreamHandler()
        ]
    )

def main():
    """Test web interface with demo data."""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # Generate demo data
        logger.info("Generating demo flashcards...")
        flashcards = generate_demo_flashcards(500)
        logger.info(f"Generated {len(flashcards)} demo flashcards")
        
        # Initialize components
        vector_analyzer = VectorAnalyzer()
        clusterer = KnowledgeClusterer()
        
        # Create vector embeddings
        logger.info("Creating vector embeddings...")
        embeddings = vector_analyzer.create_embeddings(flashcards)
        
        # Perform clustering analysis
        logger.info("Performing knowledge clustering...")
        clusters = clusterer.analyze_clusters(embeddings, flashcards)
        
        # Identify missing connections
        logger.info("Identifying missing connections...")
        missing_connections = clusterer.find_missing_connections(clusters, flashcards)
        
        # Save results
        output_dir = Path('./output')
        output_dir.mkdir(exist_ok=True)
        clusterer.save_results(clusters, missing_connections, output_dir)
        
        # Launch web interface
        logger.info("Launching web interface...")
        web_app = WebInterface(clusters, missing_connections, flashcards)
        web_app.run()
        
    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        raise

if __name__ == "__main__":
    main()