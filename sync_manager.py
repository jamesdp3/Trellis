"""
Sync Manager Module
Handles synchronization between Anki and local cache database.
"""

import time
import logging
import threading
from typing import Optional, Dict, List
from datetime import datetime, timedelta
from anki_connector import AnkiConnector
from cache_database import CacheDatabase


class SyncManager:
    """Manages synchronization between Anki and local cache."""
    
    def __init__(self, anki_connector: AnkiConnector, cache_db: CacheDatabase, 
                 sync_interval: int = 300):  # 5 minutes default
        """
        Initialize sync manager.
        
        Args:
            anki_connector: AnkiConnector instance
            cache_db: CacheDatabase instance
            sync_interval: Sync interval in seconds (default: 300)
        """
        self.anki_connector = anki_connector
        self.cache_db = cache_db
        self.sync_interval = sync_interval
        self.logger = logging.getLogger(__name__)
        self._sync_thread = None
        self._stop_sync = False
        
    def start_auto_sync(self) -> bool:
        """
        Start automatic synchronization in background.
        
        Returns:
            True if sync started successfully
        """
        if self._sync_thread and self._sync_thread.is_alive():
            self.logger.warning("Auto sync is already running")
            return False
            
        try:
            self._stop_sync = False
            self._sync_thread = threading.Thread(target=self._sync_loop, daemon=True)
            self._sync_thread.start()
            self.logger.info(f"Auto sync started with {self.sync_interval}s interval")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start auto sync: {e}")
            return False
    
    def stop_auto_sync(self):
        """Stop automatic synchronization."""
        self._stop_sync = True
        if self._sync_thread:
            self._sync_thread.join(timeout=5)
        self.logger.info("Auto sync stopped")
    
    def _sync_loop(self):
        """Main sync loop running in background thread."""
        while not self._stop_sync:
            try:
                self.sync_if_needed()
                time.sleep(self.sync_interval)
            except Exception as e:
                self.logger.error(f"Error in sync loop: {e}")
                time.sleep(60)  # Wait 1 minute before retrying
    
    def sync_if_needed(self) -> bool:
        """
        Check if sync is needed and perform it.
        
        Returns:
            True if sync was performed
        """
        try:
            # Check if Anki is available
            if not self.anki_connector.test_connection():
                self.logger.debug("Anki not available, skipping sync")
                return False
            
            # Get last sync time
            last_sync = self.cache_db.get_last_sync_time()
            
            # Check if sync is needed (every 5 minutes or if never synced)
            now = datetime.now()
            if last_sync is None or (now - last_sync) > timedelta(minutes=5):
                return self.perform_sync()
                
            return False
            
        except Exception as e:
            self.logger.error(f"Error checking sync status: {e}")
            return False
    
    def perform_sync(self, deck_name: Optional[str] = None) -> bool:
        """
        Perform synchronization with Anki.
        
        Args:
            deck_name: Specific deck to sync (None for all)
            
        Returns:
            True if sync was successful
        """
        try:
            self.logger.info(f"Starting sync for {'all decks' if not deck_name else f'deck: {deck_name}'}")
            
            # Get current Anki data
            current_cards = self.anki_connector.get_all_flashcards(
                deck_name=deck_name, 
                force_refresh=True
            )
            
            if not current_cards:
                self.logger.warning("No cards retrieved from Anki")
                return False
            
            # Get cached data for comparison
            cached_cards = self.cache_db.get_cached_flashcards(deck_name)
            
            # Compare and update cache
            changes_detected = self._compare_and_update(current_cards, cached_cards, deck_name)
            
            # Update sync metadata
            self.cache_db.update_sync_metadata(deck_name, len(current_cards))
            
            if changes_detected:
                self.logger.info(f"Sync completed with changes for {'all decks' if not deck_name else f'deck: {deck_name}'}")
            else:
                self.logger.info(f"Sync completed, no changes detected for {'all decks' if not deck_name else f'deck: {deck_name}'}")
                
            return True
            
        except Exception as e:
            self.logger.error(f"Sync failed: {e}")
            return False
    
    def _compare_and_update(self, current_cards: List[Dict], cached_cards: List[Dict], 
                           deck_name: Optional[str]) -> bool:
        """
        Compare current and cached cards, update cache if needed.
        
        Args:
            current_cards: Cards from Anki
            cached_cards: Cards from cache
            deck_name: Deck name for filtering
            
        Returns:
            True if changes were detected and applied
        """
        # Create lookup dictionaries
        current_lookup = {card['note_id']: card for card in current_cards}
        cached_lookup = {card['note_id']: card for card in cached_cards} if cached_cards else {}
        
        changes_detected = False
        
        # Check for new or modified cards
        for note_id, current_card in current_lookup.items():
            cached_card = cached_lookup.get(note_id)
            
            if not cached_card:
                # New card
                changes_detected = True
                self.logger.debug(f"New card detected: {note_id}")
            else:
                # Check if card was modified
                if self._card_modified(current_card, cached_card):
                    changes_detected = True
                    self.logger.debug(f"Modified card detected: {note_id}")
        
        # Check for deleted cards
        for note_id in cached_lookup:
            if note_id not in current_lookup:
                changes_detected = True
                self.logger.debug(f"Deleted card detected: {note_id}")
        
        # Update cache if changes detected
        if changes_detected:
            self.cache_db.invalidate_cache(deck_name)
            self.cache_db.cache_flashcards(current_cards, deck_name)
        
        return changes_detected
    
    def _card_modified(self, current_card: Dict, cached_card: Dict) -> bool:
        """
        Check if a card has been modified.
        
        Args:
            current_card: Current card data
            cached_card: Cached card data
            
        Returns:
            True if card was modified
        """
        # Compare key fields that indicate modification
        fields_to_compare = ['fields', 'tags', 'content', 'created']
        
        for field in fields_to_compare:
            if current_card.get(field) != cached_card.get(field):
                return True
                
        return False
    
    def force_sync(self, deck_name: Optional[str] = None) -> bool:
        """
        Force immediate synchronization.
        
        Args:
            deck_name: Specific deck to sync (None for all)
            
        Returns:
            True if sync was successful
        """
        self.logger.info("Forcing immediate sync...")
        return self.perform_sync(deck_name)
    
    def get_sync_status(self) -> Dict:
        """
        Get current sync status.
        
        Returns:
            Dictionary with sync status information
        """
        last_sync = self.cache_db.get_last_sync_time()
        
        return {
            "auto_sync_running": self._sync_thread and self._sync_thread.is_alive(),
            "last_sync_time": last_sync.isoformat() if last_sync else None,
            "sync_interval": self.sync_interval,
            "anki_available": self.anki_connector.test_connection()
        }