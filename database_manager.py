"""
Database Manager Module
Handles safe cloning and reading of Anki SQLite databases.
"""

import sqlite3
import shutil
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import tempfile
import os

class DatabaseManager:
    """Manages Anki database operations safely through cloning."""
    
    def __init__(self, anki_db_path: Optional[str] = None):
        """
        Initialize database manager.
        
        Args:
            anki_db_path: Path to Anki database file (optional)
        """
        self.anki_db_path = anki_db_path
        self.cloned_db_path = None
        self.logger = logging.getLogger(__name__)
        
        # Try to find Anki database automatically if not provided
        if not self.anki_db_path:
            self.anki_db_path = self._find_anki_database()
    
    def _find_anki_database(self) -> Optional[str]:
        """
        Attempt to find Anki database automatically.
        
        Returns:
            Path to Anki database if found, None otherwise
        """
        # Common Anki database locations
        possible_paths = [
            Path.home() / "AppData" / "Roaming" / "Anki2" / "User 1" / "collection.anki2",
            Path.home() / "Documents" / "Anki" / "User 1" / "collection.anki2",
            Path.home() / ".local" / "share" / "Anki2" / "User 1" / "collection.anki2",
            Path.home() / "Library" / "Application Support" / "Anki2" / "User 1" / "collection.anki2"
        ]
        
        for path in possible_paths:
            if path.exists():
                self.logger.info(f"Found Anki database at: {path}")
                return str(path)
        
        self.logger.warning("Could not automatically locate Anki database")
        return None
    
    def clone_database(self, output_path: Optional[str] = None) -> str:
        """
        Create a safe clone of the Anki database.
        
        Args:
            output_path: Path for cloned database (optional, uses temp file if not provided)
            
        Returns:
            Path to cloned database
            
        Raises:
            FileNotFoundError: If source database doesn't exist
            PermissionError: If unable to read source or write clone
        """
        if not self.anki_db_path or not Path(self.anki_db_path).exists():
            raise FileNotFoundError(f"Anki database not found: {self.anki_db_path}")
        
        if output_path:
            self.cloned_db_path = output_path
        else:
            # Create temporary file for cloned database
            temp_dir = tempfile.mkdtemp(prefix="anki_assistant_")
            self.cloned_db_path = os.path.join(temp_dir, "collection_clone.anki2")
        
        try:
            self.logger.info(f"Cloning database from {self.anki_db_path} to {self.cloned_db_path}")
            shutil.copy2(self.anki_db_path, self.cloned_db_path)
            self.logger.info("Database cloned successfully")
            return self.cloned_db_path
            
        except Exception as e:
            self.logger.error(f"Failed to clone database: {e}")
            raise
    
    def get_connection(self) -> sqlite3.Connection:
        """
        Get connection to cloned database.
        
        Returns:
            SQLite connection object
            
        Raises:
            RuntimeError: If database hasn't been cloned yet
        """
        if not self.cloned_db_path or not Path(self.cloned_db_path).exists():
            raise RuntimeError("Database must be cloned before accessing. Call clone_database() first.")
        
        conn = sqlite3.connect(self.cloned_db_path)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        return conn
    
    def extract_flashcards(self) -> List[Dict[str, Any]]:
        """
        Extract all flashcard data from the cloned database.
        
        Returns:
            List of flashcard dictionaries
        """
        self.logger.info("Extracting flashcards from database...")
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Query to get notes with their fields and metadata
            query = """
            SELECT 
                n.id as note_id,
                n.mid as model_id,
                n.flds as fields,
                n.tags,
                n.mod as modified,
                m.name as model_name,
                d.name as deck_name
            FROM notes n
            LEFT JOIN col c ON 1=1
            LEFT JOIN (
                SELECT id, name FROM json_each(c.models) 
                WHERE json_extract(value, '$.id') = n.mid
            ) m ON m.id = n.mid
            LEFT JOIN (
                SELECT 
                    n2.id as note_id,
                    d2.name as deck_name
                FROM notes n2
                JOIN cards c2 ON c2.nid = n2.id
                JOIN (
                    SELECT id, name FROM json_each((SELECT decks FROM col))
                ) d2 ON d2.id = c2.did
                GROUP BY n2.id
            ) d ON d.note_id = n.id
            """
            
            try:
                cursor.execute(query)
                rows = cursor.fetchall()
            except sqlite3.Error:
                # Fallback to simpler query if the complex one fails
                self.logger.warning("Complex query failed, using fallback query")
                cursor.execute("""
                SELECT 
                    id as note_id,
                    mid as model_id,
                    flds as fields,
                    tags,
                    mod as modified
                FROM notes
                """)
                rows = cursor.fetchall()
            
            flashcards = []
            for row in rows:
                # Parse fields (Anki stores fields as \x1f separated values)
                field_values = row['fields'].split('\x1f') if row['fields'] else []
                
                flashcard = {
                    'note_id': row['note_id'],
                    'model_id': row['model_id'],
                    'model_name': row.get('model_name', 'Unknown'),
                    'deck_name': row.get('deck_name', 'Unknown'),
                    'fields': field_values,
                    'tags': row['tags'].split() if row['tags'] else [],
                    'modified': row['modified'],
                    'content': self._combine_fields(field_values)
                }
                flashcards.append(flashcard)
            
            self.logger.info(f"Extracted {len(flashcards)} flashcards")
            return flashcards
    
    def _combine_fields(self, field_values: List[str]) -> str:
        """
        Combine field values into a single content string.
        
        Args:
            field_values: List of field values
            
        Returns:
            Combined content string
        """
        import re
        
        content_parts = []
        for i, field_value in enumerate(field_values):
            if field_value.strip():
                # Remove HTML tags
                clean_text = re.sub(r'<[^>]+>', '', field_value)
                clean_text = clean_text.strip()
                if clean_text:
                    content_parts.append(clean_text)
        
        return " | ".join(content_parts)
    
    def get_deck_info(self) -> List[Dict[str, Any]]:
        """
        Get information about all decks.
        
        Returns:
            List of deck information dictionaries
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Get deck configuration from col table
            cursor.execute("SELECT decks FROM col")
            decks_json = cursor.fetchone()['decks']
            
            import json
            decks_data = json.loads(decks_json)
            
            deck_info = []
            for deck_id, deck_data in decks_data.items():
                deck_info.append({
                    'id': int(deck_id),
                    'name': deck_data['name'],
                    'description': deck_data.get('desc', ''),
                    'created': deck_data.get('mod', 0)
                })
            
            return deck_info
    
    def get_model_info(self) -> List[Dict[str, Any]]:
        """
        Get information about all note models/types.
        
        Returns:
            List of model information dictionaries
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Get model configuration from col table
            cursor.execute("SELECT models FROM col")
            models_json = cursor.fetchone()['models']
            
            import json
            models_data = json.loads(models_json)
            
            model_info = []
            for model_id, model_data in models_data.items():
                field_names = [field['name'] for field in model_data.get('flds', [])]
                
                model_info.append({
                    'id': int(model_id),
                    'name': model_data['name'],
                    'field_names': field_names,
                    'field_count': len(field_names),
                    'created': model_data.get('mod', 0)
                })
            
            return model_info
    
    def cleanup(self):
        """Clean up temporary files."""
        if self.cloned_db_path and Path(self.cloned_db_path).exists():
            try:
                # Remove the cloned database file
                os.remove(self.cloned_db_path)
                
                # Remove temporary directory if it's empty
                temp_dir = Path(self.cloned_db_path).parent
                if temp_dir.name.startswith("anki_assistant_"):
                    try:
                        temp_dir.rmdir()
                    except OSError:
                        pass  # Directory not empty, leave it
                        
                self.logger.info("Cleaned up temporary database files")
            except Exception as e:
                self.logger.warning(f"Failed to cleanup temporary files: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.cleanup()