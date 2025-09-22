#!/usr/bin/env python3
"""
AI-Powered Anki Assistant
A tool to analyze your Anki flashcard database, create vector embeddings,
identify knowledge clusters, and find missing connections.
"""

import argparse
import logging
from pathlib import Path
from anki_connector import AnkiConnector
from database_manager import DatabaseManager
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
    """Main entry point for the Anki Assistant."""
    parser = argparse.ArgumentParser(description='AI-Powered Anki Assistant')
    parser.add_argument('--anki-db', type=str, help='Path to Anki database file')
    parser.add_argument('--output-dir', type=str, default='./output', 
                       help='Output directory for analysis results')
    parser.add_argument('--web-interface', action='store_true', 
                       help='Launch web interface for visualization')
    parser.add_argument('--cluster-only', action='store_true',
                       help='Only perform clustering analysis')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Limit processing to N flashcards for faster benchmarking (e.g., 500)')
    parser.add_argument('--deck', type=str, default=None,
                       help='Specific Anki deck to analyze (e.g., "1Science::1.0")')
    
    args = parser.parse_args()
    
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize components
        logger.info("Initializing Anki Assistant...")
        
        # Try to get flashcards from AnkiConnect first
        flashcards = []
        try:
            logging.info("Attempting to connect to AnkiConnect...")
            connector = AnkiConnector()
            if connector.test_connection():
                logging.info("AnkiConnect connection successful")
                flashcards = connector.get_all_flashcards(limit=args.sample_size, deck_name=args.deck)
                logging.info(f"Retrieved {len(flashcards)} flashcards from AnkiConnect")
            else:
                logging.warning("AnkiConnect not available")
        except Exception as e:
            logging.warning(f"AnkiConnect failed: {e}")
        
        # If no flashcards from AnkiConnect, try database
        if not flashcards and args.anki_db:
            try:
                logging.info(f"Attempting to read database: {args.anki_db}")
                db_manager = DatabaseManager()
                flashcards = db_manager.extract_flashcards(args.anki_db)
                logging.info(f"Retrieved {len(flashcards)} flashcards from database")
            except Exception as e:
                logging.error(f"Database reading failed: {e}")
        
        # If still no flashcards, use demo data
        if not flashcards:
            logging.info("No flashcards found, using demo data for testing")
            from demo_data import generate_demo_flashcards
            flashcards = generate_demo_flashcards(100)
            logging.info(f"Generated {len(flashcards)} demo flashcards")
        
        # Apply sample size limit if specified
        if args.sample_size and len(flashcards) > args.sample_size:
            logging.info(f"Limiting processing to {args.sample_size} flashcards (from {len(flashcards)} total)")
            flashcards = flashcards[:args.sample_size]
        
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
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True)
        
        clusterer.save_results(clusters, missing_connections, output_dir)
        
        # Launch web interface if requested
        if args.web_interface:
            logger.info("Launching web interface...")
            web_app = WebInterface(clusters, missing_connections, flashcards, vector_analyzer)
            web_app.run()
        
        logger.info("Analysis complete!")
        
    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        raise

if __name__ == "__main__":
    main()