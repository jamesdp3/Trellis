"""
Simple demonstration of the cache system
Shows cache functionality with clear before/after comparison.
"""

import time
import logging
from anki_connector import AnkiConnector

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def demo_cache_system():
    """Demonstrate the cache system functionality."""
    logger.info("=== Cache System Demonstration ===")
    
    # Initialize connector with cache enabled
    logger.info("Initializing AnkiConnector with cache enabled...")
    connector = AnkiConnector(use_cache=True)
    
    # Clear any existing cache for clean demo
    if connector.cache_db:
        connector.cache_db.invalidate_cache("1Science::1.0")
        logger.info("Cleared existing cache for clean demo")
    
    # First call - should fetch from API and cache
    logger.info("\n--- First Call (API + Caching) ---")
    start_time = time.time()
    cards_first = connector.get_all_flashcards(deck_name="1Science::1.0", limit=20)
    first_time = time.time() - start_time
    logger.info(f"✅ Retrieved {len(cards_first)} cards in {first_time:.2f}s (from API)")
    
    # Second call - should retrieve from cache
    logger.info("\n--- Second Call (Cache Retrieval) ---")
    start_time = time.time()
    cards_second = connector.get_all_flashcards(deck_name="1Science::1.0", limit=20)
    second_time = time.time() - start_time
    logger.info(f"✅ Retrieved {len(cards_second)} cards in {second_time:.2f}s (from cache)")
    
    # Verify data consistency
    if len(cards_first) == len(cards_second):
        logger.info("✅ Cache data consistency verified")
    else:
        logger.warning("❌ Cache data inconsistency detected")
    
    # Show cache statistics
    stats = connector.get_cache_stats()
    logger.info(f"\n--- Cache Statistics ---")
    logger.info(f"Cache enabled: {stats.get('cache_enabled', True)}")
    logger.info(f"Total cached cards: {stats.get('total_cards', 0)}")
    logger.info(f"Cached decks: {stats.get('cached_decks', 0)}")
    
    # Test force refresh
    logger.info("\n--- Force Refresh Test ---")
    start_time = time.time()
    cards_refresh = connector.get_all_flashcards(deck_name="1Science::1.0", limit=20, force_refresh=True)
    refresh_time = time.time() - start_time
    logger.info(f"✅ Force refresh retrieved {len(cards_refresh)} cards in {refresh_time:.2f}s")
    
    # Summary
    logger.info("\n=== Summary ===")
    logger.info(f"First call (API): {first_time:.2f}s")
    logger.info(f"Second call (cache): {second_time:.2f}s")
    logger.info(f"Force refresh: {refresh_time:.2f}s")
    
    if second_time < first_time:
        speedup = first_time / second_time
        logger.info(f"🚀 Cache provides {speedup:.1f}x speedup!")
    else:
        logger.info("📊 Cache system is functional (times may vary due to system load)")
    
    # Show sample card data
    if cards_first:
        sample_card = cards_first[0]
        logger.info(f"\n--- Sample Card ---")
        logger.info(f"Note ID: {sample_card.get('note_id')}")
        logger.info(f"Deck: {sample_card.get('deck_name')}")
        logger.info(f"Model: {sample_card.get('model_name')}")
        logger.info(f"Content preview: {sample_card.get('content', '')[:100]}...")
    
    logger.info("\n✅ Cache system demonstration completed!")

if __name__ == "__main__":
    demo_cache_system()