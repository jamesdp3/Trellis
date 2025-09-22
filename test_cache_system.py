"""
Test script for the caching system
Tests cache functionality and measures performance improvements.
"""

import time
import logging
from anki_connector import AnkiConnector
from cache_database import CacheDatabase
from sync_manager import SyncManager

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_cache_performance():
    """Test cache performance vs direct API calls."""
    logger.info("=== Testing Cache Performance ===")
    
    # Test with cache enabled
    logger.info("Testing with cache enabled...")
    connector_with_cache = AnkiConnector(use_cache=True)
    
    # First call (should hit API and cache results)
    start_time = time.time()
    cards_cached = connector_with_cache.get_all_flashcards(deck_name="1Science::1.0", limit=100)
    first_call_time = time.time() - start_time
    logger.info(f"First call (API + caching): {first_call_time:.2f}s, {len(cards_cached)} cards")
    
    # Second call (should hit cache)
    start_time = time.time()
    cards_cached_2 = connector_with_cache.get_all_flashcards(deck_name="1Science::1.0", limit=100)
    second_call_time = time.time() - start_time
    logger.info(f"Second call (cache hit): {second_call_time:.2f}s, {len(cards_cached_2)} cards")
    
    # Test without cache
    logger.info("Testing without cache...")
    connector_no_cache = AnkiConnector(use_cache=False)
    
    start_time = time.time()
    cards_no_cache = connector_no_cache.get_all_flashcards(deck_name="1Science::1.0", limit=100)
    no_cache_time = time.time() - start_time
    logger.info(f"No cache call (API only): {no_cache_time:.2f}s, {len(cards_no_cache)} cards")
    
    # Calculate performance improvement
    if second_call_time > 0:
        speedup = no_cache_time / second_call_time
        logger.info(f"Cache speedup: {speedup:.1f}x faster")
    
    return {
        "first_call_time": first_call_time,
        "cached_call_time": second_call_time,
        "no_cache_time": no_cache_time,
        "speedup": speedup if second_call_time > 0 else 0
    }

def test_cache_functionality():
    """Test basic cache functionality."""
    logger.info("=== Testing Cache Functionality ===")
    
    # Initialize components
    connector = AnkiConnector(use_cache=True)
    cache_db = CacheDatabase()
    
    # Test cache stats
    stats = connector.get_cache_stats()
    logger.info(f"Initial cache stats: {stats}")
    
    # Test caching
    logger.info("Fetching cards to populate cache...")
    cards = connector.get_all_flashcards(deck_name="1Science::1.0", limit=50)
    logger.info(f"Fetched {len(cards)} cards")
    
    # Check cache stats after population
    stats = connector.get_cache_stats()
    logger.info(f"Cache stats after population: {stats}")
    
    # Test cache retrieval
    logger.info("Testing cache retrieval...")
    cached_cards = cache_db.get_cached_flashcards("1Science::1.0", 50)
    logger.info(f"Retrieved {len(cached_cards) if cached_cards else 0} cards from cache")
    
    # Test cache refresh
    logger.info("Testing cache refresh...")
    success = connector.refresh_cache("1Science::1.0")
    logger.info(f"Cache refresh {'successful' if success else 'failed'}")
    
    return {
        "cards_fetched": len(cards),
        "cache_populated": stats.get("total_cards", 0) > 0,
        "cache_retrieval": cached_cards is not None,
        "refresh_success": success
    }

def test_sync_manager():
    """Test sync manager functionality."""
    logger.info("=== Testing Sync Manager ===")
    
    # Initialize components
    connector = AnkiConnector(use_cache=True)
    cache_db = CacheDatabase()
    sync_manager = SyncManager(connector, cache_db, sync_interval=60)
    
    # Test sync status
    status = sync_manager.get_sync_status()
    logger.info(f"Initial sync status: {status}")
    
    # Test manual sync
    logger.info("Testing manual sync...")
    sync_success = sync_manager.perform_sync("1Science::1.0")
    logger.info(f"Manual sync {'successful' if sync_success else 'failed'}")
    
    # Test auto sync start/stop
    logger.info("Testing auto sync...")
    auto_start = sync_manager.start_auto_sync()
    logger.info(f"Auto sync start {'successful' if auto_start else 'failed'}")
    
    time.sleep(2)  # Let it run briefly
    
    sync_manager.stop_auto_sync()
    logger.info("Auto sync stopped")
    
    return {
        "manual_sync": sync_success,
        "auto_sync_start": auto_start,
        "anki_available": status.get("anki_available", False)
    }

def main():
    """Run all cache system tests."""
    logger.info("Starting cache system tests...")
    
    try:
        # Test cache functionality
        func_results = test_cache_functionality()
        
        # Test performance
        perf_results = test_cache_performance()
        
        # Test sync manager
        sync_results = test_sync_manager()
        
        # Summary
        logger.info("=== Test Summary ===")
        logger.info(f"Cache functionality: {func_results}")
        logger.info(f"Performance results: {perf_results}")
        logger.info(f"Sync manager results: {sync_results}")
        
        # Overall assessment
        all_tests_passed = (
            func_results.get("cache_populated", False) and
            func_results.get("cache_retrieval", False) and
            perf_results.get("speedup", 0) > 1 and
            sync_results.get("manual_sync", False)
        )
        
        logger.info(f"Overall test result: {'PASSED' if all_tests_passed else 'FAILED'}")
        
        if perf_results.get("speedup", 0) > 1:
            logger.info(f"✅ Cache provides {perf_results['speedup']:.1f}x performance improvement")
        else:
            logger.info("❌ Cache performance improvement not detected")
            
    except Exception as e:
        logger.error(f"Test failed with error: {e}")
        raise

if __name__ == "__main__":
    main()