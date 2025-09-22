"""
Cache Database Module
Handles local SQLite caching of flashcards to reduce AnkiConnect API calls.
"""

import sqlite3
import json
import logging
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta

class CacheDatabase:
    """Manages local SQLite cache for flashcards and metadata."""
    
    def __init__(self, cache_path: str = "cache/flashcards.db"):
        """
        Initialize cache database.
        
        Args:
            cache_path: Path to cache database file
        """
        self.cache_path = Path(cache_path)
        self.db_path = str(self.cache_path)  # Add db_path attribute for compatibility
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        self._init_database()
    
    def _init_database(self):
        """Initialize database tables if they don't exist."""
        with sqlite3.connect(self.cache_path) as conn:
            cursor = conn.cursor()
            
            # Create flashcards table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS flashcards (
                    note_id INTEGER PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    deck_name TEXT NOT NULL,
                    fields TEXT NOT NULL,  -- JSON string
                    tags TEXT NOT NULL,    -- JSON string
                    content TEXT NOT NULL,
                    created INTEGER NOT NULL,
                    cached_at INTEGER NOT NULL,
                    content_hash TEXT NOT NULL
                )
            """)
            
            # Create decks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS decks (
                    name TEXT PRIMARY KEY,
                    card_count INTEGER NOT NULL DEFAULT 0,
                    last_updated INTEGER NOT NULL
                )
            """)
            
            # Create sync metadata table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sync_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            """)
            
            # Create indexes for better performance
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_flashcards_deck ON flashcards(deck_name)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_flashcards_cached_at ON flashcards(cached_at)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_flashcards_content_hash ON flashcards(content_hash)")
            
            conn.commit()
            self.logger.info("Cache database initialized")
    
    def _calculate_content_hash(self, flashcard: Dict[str, Any]) -> str:
        """
        Calculate hash of flashcard content for change detection.
        
        Args:
            flashcard: Flashcard dictionary
            
        Returns:
            SHA256 hash of content
        """
        content_str = json.dumps({
            'fields': flashcard.get('fields', {}),
            'tags': flashcard.get('tags', []),
            'model_name': flashcard.get('model_name', ''),
            'deck_name': flashcard.get('deck_name', '')
        }, sort_keys=True)
        return hashlib.sha256(content_str.encode()).hexdigest()
    
    def cache_flashcards(self, flashcards: List[Dict[str, Any]], deck_name: Optional[str] = None):
        """
        Cache flashcards in the database.
        
        Args:
            flashcards: List of flashcard dictionaries
            deck_name: Optional deck name filter
        """
        if not flashcards:
            return
            
        self.logger.info(f"Caching {len(flashcards)} flashcards...")
        
        with sqlite3.connect(self.cache_path) as conn:
            cursor = conn.cursor()
            cached_at = int(datetime.now().timestamp())
            
            for flashcard in flashcards:
                content_hash = self._calculate_content_hash(flashcard)
                
                cursor.execute("""
                    INSERT OR REPLACE INTO flashcards 
                    (note_id, model_name, deck_name, fields, tags, content, created, cached_at, content_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    flashcard.get('note_id'),
                    flashcard.get('model_name', ''),
                    flashcard.get('deck_name', ''),
                    json.dumps(flashcard.get('fields', {})),
                    json.dumps(flashcard.get('tags', [])),
                    flashcard.get('content', ''),
                    flashcard.get('created', 0),
                    cached_at,
                    content_hash
                ))
            
            # Update deck metadata
            if deck_name:
                cursor.execute("""
                    INSERT OR REPLACE INTO decks (name, card_count, last_updated)
                    VALUES (?, ?, ?)
                """, (deck_name, len(flashcards), cached_at))
            
            conn.commit()
            self.logger.info(f"Successfully cached {len(flashcards)} flashcards")
    
    def get_cached_flashcards(self, deck_name: Optional[str] = None, 
                            limit: Optional[int] = None,
                            max_age_hours: int = 24) -> List[Dict[str, Any]]:
        """
        Retrieve cached flashcards.
        
        Args:
            deck_name: Optional deck name filter
            limit: Maximum number of flashcards to return
            max_age_hours: Maximum age of cached data in hours
            
        Returns:
            List of cached flashcard dictionaries
        """
        cutoff_time = int((datetime.now() - timedelta(hours=max_age_hours)).timestamp())
        
        with sqlite3.connect(self.cache_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            query = """
                SELECT note_id, model_name, deck_name, fields, tags, content, created
                FROM flashcards 
                WHERE cached_at > ?
            """
            params = [cutoff_time]
            
            if deck_name:
                query += " AND deck_name = ?"
                params.append(deck_name)
            
            if limit:
                query += " LIMIT ?"
                params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            flashcards = []
            for row in rows:
                flashcard = {
                    'note_id': row['note_id'],
                    'model_name': row['model_name'],
                    'deck_name': row['deck_name'],
                    'fields': json.loads(row['fields']),
                    'tags': json.loads(row['tags']),
                    'content': row['content'],
                    'created': row['created']
                }
                flashcards.append(flashcard)
            
            self.logger.info(f"Retrieved {len(flashcards)} cached flashcards")
            return flashcards
    
    def is_cache_valid(self, deck_name: Optional[str] = None, max_age_hours: int = 24) -> bool:
        """
        Check if cached data is still valid.
        
        Args:
            deck_name: Optional deck name to check
            max_age_hours: Maximum age of cached data in hours
            
        Returns:
            True if cache is valid, False otherwise
        """
        cutoff_time = int((datetime.now() - timedelta(hours=max_age_hours)).timestamp())
        
        with sqlite3.connect(self.cache_path) as conn:
            cursor = conn.cursor()
            
            if deck_name:
                cursor.execute("""
                    SELECT COUNT(*) FROM flashcards 
                    WHERE deck_name = ? AND cached_at > ?
                """, (deck_name, cutoff_time))
            else:
                cursor.execute("""
                    SELECT COUNT(*) FROM flashcards 
                    WHERE cached_at > ?
                """, (cutoff_time,))
            
            count = cursor.fetchone()[0]
            return count > 0
    
    def invalidate_cache(self, deck_name: Optional[str] = None):
        """
        Invalidate cached data.
        
        Args:
            deck_name: Optional deck name to invalidate (None for all)
        """
        with sqlite3.connect(self.cache_path) as conn:
            cursor = conn.cursor()
            
            if deck_name:
                cursor.execute("DELETE FROM flashcards WHERE deck_name = ?", (deck_name,))
                cursor.execute("DELETE FROM decks WHERE name = ?", (deck_name,))
                self.logger.info(f"Invalidated cache for deck: {deck_name}")
            else:
                cursor.execute("DELETE FROM flashcards")
                cursor.execute("DELETE FROM decks")
                cursor.execute("DELETE FROM sync_metadata")
                self.logger.info("Invalidated entire cache")
            
            conn.commit()
    
    def get_last_sync_time(self, deck_name: Optional[str] = None) -> Optional[datetime]:
        """
        Get the last sync time for a deck or globally.
        
        Args:
            deck_name: Specific deck name (None for global)
            
        Returns:
            Last sync time or None if never synced
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                if deck_name:
                    cursor.execute("""
                        SELECT last_sync FROM sync_metadata 
                        WHERE deck_name = ?
                    """, (deck_name,))
                else:
                    cursor.execute("""
                        SELECT MAX(last_sync) FROM sync_metadata
                    """)
                
                result = cursor.fetchone()
                if result and result[0]:
                    return datetime.fromisoformat(result[0])
                    
                return None
                
        except Exception as e:
            self.logger.error(f"Failed to get last sync time: {e}")
            return None
    
    def update_sync_metadata(self, deck_name: Optional[str], card_count: int):
        """
        Update sync metadata for a deck.
        
        Args:
            deck_name: Deck name (None for global)
            card_count: Number of cards synced
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                now = datetime.now().isoformat()
                deck_key = deck_name or "global"
                
                cursor.execute("""
                    INSERT OR REPLACE INTO sync_metadata 
                    (deck_name, last_sync, card_count, content_hash)
                    VALUES (?, ?, ?, ?)
                """, (deck_key, now, card_count, ""))
                
                conn.commit()
                self.logger.debug(f"Updated sync metadata for {deck_key}")
                
        except Exception as e:
            self.logger.error(f"Failed to update sync metadata: {e}")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        with sqlite3.connect(self.cache_path) as conn:
            cursor = conn.cursor()
            
            # Total flashcards
            cursor.execute("SELECT COUNT(*) FROM flashcards")
            total_cards = cursor.fetchone()[0]
            
            # Deck counts
            cursor.execute("""
                SELECT deck_name, COUNT(*) as count 
                FROM flashcards 
                GROUP BY deck_name 
                ORDER BY count DESC
            """)
            deck_stats = dict(cursor.fetchall())
            
            # Cache age
            cursor.execute("SELECT MIN(cached_at), MAX(cached_at) FROM flashcards")
            min_time, max_time = cursor.fetchone()
            
            cache_age = None
            if max_time:
                cache_age = datetime.now() - datetime.fromtimestamp(max_time)
            
            return {
                'total_cards': total_cards,
                'deck_stats': deck_stats,
                'cache_age_hours': cache_age.total_seconds() / 3600 if cache_age else None,
                'oldest_cache': datetime.fromtimestamp(min_time) if min_time else None,
                'newest_cache': datetime.fromtimestamp(max_time) if max_time else None
            }
    
    def set_sync_metadata(self, key: str, value: str):
        """
        Set sync metadata.
        
        Args:
            key: Metadata key
            value: Metadata value
        """
        with sqlite3.connect(self.cache_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO sync_metadata (key, value, updated_at)
                VALUES (?, ?, ?)
            """, (key, value, int(datetime.now().timestamp())))
            conn.commit()
    
    def get_sync_metadata(self, key: str) -> Optional[str]:
        """
        Get sync metadata.
        
        Args:
            key: Metadata key
            
        Returns:
            Metadata value or None if not found
        """
        with sqlite3.connect(self.cache_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM sync_metadata WHERE key = ?", (key,))
            result = cursor.fetchone()
            return result[0] if result else None