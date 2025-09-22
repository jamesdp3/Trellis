"""
AnkiConnect Integration Module
Handles communication with Anki through AnkiConnect add-on via HTTP requests.
"""

import json
import requests
import logging
from typing import Dict, List, Any, Optional
from cache_database import CacheDatabase

class AnkiConnector:
    """Handles communication with Anki through AnkiConnect."""
    
    def __init__(self, host: str = "localhost", port: int = 8765, use_cache: bool = True):
        """
        Initialize AnkiConnect client.
        
        Args:
            host: AnkiConnect host (default: localhost)
            port: AnkiConnect port (default: 8765)
            use_cache: Whether to use local caching (default: True)
        """
        self.base_url = f"http://{host}:{port}"
        self.logger = logging.getLogger(__name__)
        self.use_cache = use_cache
        
        if self.use_cache:
            self.cache_db = CacheDatabase()
            self.logger.info("Cache database initialized")
        else:
            self.cache_db = None
        
    def _make_request(self, action: str, params: Optional[Dict] = None) -> Any:
        """
        Make a request to AnkiConnect.
        
        Args:
            action: AnkiConnect action to perform
            params: Parameters for the action
            
        Returns:
            Response from AnkiConnect
            
        Raises:
            ConnectionError: If unable to connect to AnkiConnect
            ValueError: If AnkiConnect returns an error
        """
        payload = {
            "action": action,
            "version": 6
        }
        
        if params:
            payload["params"] = params
            
        try:
            response = requests.post(self.base_url, json=payload, timeout=10)
            response.raise_for_status()
            
            result = response.json()
            
            if result.get("error"):
                raise ValueError(f"AnkiConnect error: {result['error']}")
                
            return result.get("result")
            
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Failed to connect to AnkiConnect: {e}")
    
    def test_connection(self) -> bool:
        """
        Test connection to AnkiConnect.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            version = self._make_request("version")
            self.logger.info(f"Connected to AnkiConnect version {version}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to connect to AnkiConnect: {e}")
            return False
    
    def get_deck_names(self) -> List[str]:
        """
        Get all deck names.
        
        Returns:
            List of deck names
        """
        return self._make_request("deckNames")
    
    def get_note_ids(self, query: str = "") -> List[int]:
        """
        Get note IDs matching a query.
        
        Args:
            query: Search query (empty string returns all notes)
            
        Returns:
            List of note IDs
        """
        return self._make_request("findNotes", {"query": query})
    
    def get_notes_info(self, note_ids: List[int]) -> List[Dict]:
        """
        Get detailed information for notes.
        
        Args:
            note_ids: List of note IDs
            
        Returns:
            List of note information dictionaries
        """
        return self._make_request("notesInfo", {"notes": note_ids})
    
    def get_cards_info(self, card_ids: List[int]) -> List[Dict]:
        """
        Get detailed information for cards.
        
        Args:
            card_ids: List of card IDs
            
        Returns:
            List of card information dictionaries
        """
        return self._make_request("cardsInfo", {"cards": card_ids})
    
    def find_cards(self, query: str = "") -> List[int]:
        """
        Find card IDs matching a query.
        
        Args:
            query: Search query (empty string returns all cards)
            
        Returns:
            List of card IDs
        """
        return self._make_request("findCards", {"query": query})
    
    def get_all_flashcards(self, limit: Optional[int] = None, deck_name: Optional[str] = None, force_refresh: bool = False) -> List[Dict]:
        """
        Get all flashcards with their content and metadata.
        
        Args:
            limit: Maximum number of flashcards to fetch (None for all)
            deck_name: Specific deck to fetch from (None for all decks)
            force_refresh: Force refresh from API, bypassing cache
        
        Returns:
            List of flashcard dictionaries with content and metadata
        """
        # Check cache first if enabled and not forcing refresh
        if self.use_cache and self.cache_db and not force_refresh:
            cached_cards = self.cache_db.get_cached_flashcards(deck_name, limit)
            if cached_cards:
                self.logger.info(f"Retrieved {len(cached_cards)} flashcards from cache")
                return cached_cards
        
        # Fetch from API if cache miss or disabled
        if deck_name:
            if limit:
                self.logger.info(f"Fetching up to {limit} flashcards from deck '{deck_name}' via API...")
            else:
                self.logger.info(f"Fetching all flashcards from deck '{deck_name}' via API...")
        else:
            if limit:
                self.logger.info(f"Fetching up to {limit} flashcards from Anki via API...")
            else:
                self.logger.info("Fetching all flashcards from Anki via API...")
        
        # Get note IDs with deck filter if specified
        query = f'deck:"{deck_name}"' if deck_name else ""
        note_ids = self.get_note_ids(query)
        self.logger.info(f"Found {len(note_ids)} notes")
        
        # Limit the number of notes if specified
        if limit and len(note_ids) > limit:
            note_ids = note_ids[:limit]
            self.logger.info(f"Limited to first {len(note_ids)} notes")
        
        # Get note information in batches to avoid overwhelming AnkiConnect
        batch_size = 100
        all_notes = []
        
        for i in range(0, len(note_ids), batch_size):
            batch_ids = note_ids[i:i + batch_size]
            batch_notes = self.get_notes_info(batch_ids)
            all_notes.extend(batch_notes)
            
            if i % (batch_size * 10) == 0:
                self.logger.info(f"Processed {i + len(batch_ids)} notes...")
        
        # Process notes into flashcard format
        flashcards = []
        for note in all_notes:
            flashcard = {
                'note_id': note['noteId'],
                'model_name': note['modelName'],
                'deck_name': note.get('deckName', 'Unknown'),
                'fields': note['fields'],
                'tags': note['tags'],
                'content': self._extract_content(note['fields']),
                'created': note.get('mod', 0)  # Modification time as proxy for creation
            }
            flashcards.append(flashcard)
        
        # Cache the results if caching is enabled
        if self.use_cache and self.cache_db and flashcards:
            self.cache_db.cache_flashcards(flashcards, deck_name)
            self.logger.info(f"Cached {len(flashcards)} flashcards")
        
        self.logger.info(f"Successfully processed {len(flashcards)} flashcards")
        return flashcards
    
    def refresh_cache(self, deck_name: Optional[str] = None) -> bool:
        """
        Refresh the cache by invalidating and re-fetching data.
        
        Args:
            deck_name: Specific deck to refresh (None for all)
            
        Returns:
            True if refresh was successful
        """
        if not self.use_cache or not self.cache_db:
            self.logger.warning("Cache is not enabled")
            return False
            
        try:
            # Invalidate cache
            self.cache_db.invalidate_cache(deck_name)
            
            # Re-fetch data
            self.get_all_flashcards(deck_name=deck_name, force_refresh=True)
            
            self.logger.info(f"Cache refreshed for {'all decks' if not deck_name else f'deck: {deck_name}'}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to refresh cache: {e}")
            return False
    
    def get_cache_stats(self) -> Dict:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        if not self.use_cache or not self.cache_db:
            return {"cache_enabled": False}
            
        return self.cache_db.get_cache_stats()
    
    def _extract_content(self, fields: Dict[str, Dict]) -> str:
        """
        Extract text content from note fields.
        
        Args:
            fields: Dictionary of field names to field data
            
        Returns:
            Combined text content from all fields
        """
        content_parts = []
        
        for field_name, field_data in fields.items():
            field_value = field_data.get('value', '')
            if field_value:
                # Remove HTML tags and clean up text
                import re
                clean_text = re.sub(r'<[^>]+>', '', field_value)
                clean_text = clean_text.strip()
                if clean_text:
                    content_parts.append(f"{field_name}: {clean_text}")
        
        return " | ".join(content_parts)
    
    def get_deck_stats(self) -> Dict[str, Dict]:
        """
        Get statistics for all decks.
        
        Returns:
            Dictionary mapping deck names to their statistics
        """
        deck_names = self.get_deck_names()
        stats = {}
        
        for deck_name in deck_names:
            try:
                deck_stats = self._make_request("getDeckStats", {"deck": deck_name})
                stats[deck_name] = deck_stats
            except Exception as e:
                self.logger.warning(f"Failed to get stats for deck {deck_name}: {e}")
                
        return stats