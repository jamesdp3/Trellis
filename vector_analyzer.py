"""
Vector Analyzer Module
Creates vector embeddings and manages vector database for flashcard content analysis.
"""

import numpy as np
import faiss
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import json
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap

class VectorAnalyzer:
    """Handles vector embedding creation and similarity analysis for flashcards."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_dir: Optional[str] = None):
        """
        Initialize vector analyzer.
        
        Args:
            model_name: Name of the sentence transformer model to use
            cache_dir: Directory to cache embeddings and models
        """
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else Path("./cache")
        self.cache_dir.mkdir(exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.index = None
        self.embeddings = None
        self.flashcard_metadata = None
        
    def _load_model(self):
        """Load the sentence transformer model."""
        if self.model is None:
            self.logger.info(f"Loading sentence transformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.logger.info("Model loaded successfully")
    
    def create_embeddings(self, flashcards: List[Dict[str, Any]], 
                         force_refresh: bool = False) -> np.ndarray:
        """
        Create vector embeddings for flashcard content.
        
        Args:
            flashcards: List of flashcard dictionaries
            force_refresh: Force recreation of embeddings even if cached
            
        Returns:
            NumPy array of embeddings
        """
        cache_file = self.cache_dir / f"embeddings_{self.model_name.replace('/', '_')}.pkl"
        metadata_file = self.cache_dir / f"metadata_{self.model_name.replace('/', '_')}.json"
        
        # Try to load cached embeddings
        if not force_refresh and cache_file.exists() and metadata_file.exists():
            try:
                self.logger.info("Loading cached embeddings...")
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    self.embeddings = cached_data['embeddings']
                
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    self.flashcard_metadata = json.load(f)
                
                if len(self.embeddings) == len(flashcards):
                    self.logger.info(f"Loaded {len(self.embeddings)} cached embeddings")
                    return self.embeddings
                else:
                    self.logger.info("Cached embeddings count mismatch, regenerating...")
            except Exception as e:
                self.logger.warning(f"Failed to load cached embeddings: {e}")
        
        # Create new embeddings
        self._load_model()
        
        self.logger.info(f"Creating embeddings for {len(flashcards)} flashcards...")
        
        # Extract text content for embedding
        texts = []
        metadata = []
        
        for flashcard in flashcards:
            # Combine all relevant text content
            content_parts = []
            
            # Add main content
            if flashcard.get('content'):
                content_parts.append(flashcard['content'])
            
            # Add tags as context
            if flashcard.get('tags'):
                content_parts.append(" ".join(flashcard['tags']))
            
            # Add deck name as context
            if flashcard.get('deck_name'):
                content_parts.append(f"Deck: {flashcard['deck_name']}")
            
            text = " | ".join(content_parts)
            texts.append(text)
            
            # Store metadata for later use
            metadata.append({
                'note_id': flashcard['note_id'],
                'deck_name': flashcard.get('deck_name', 'Unknown'),
                'tags': flashcard.get('tags', []),
                'model_name': flashcard.get('model_name', 'Unknown'),
                'content': flashcard.get('content', '')
            })
        
        # Create embeddings in batches
        batch_size = 32
        embeddings_list = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Creating embeddings"):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch_texts, show_progress_bar=False)
            embeddings_list.append(batch_embeddings)
        
        self.embeddings = np.vstack(embeddings_list)
        self.flashcard_metadata = metadata
        
        # Cache the embeddings
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump({'embeddings': self.embeddings}, f)
            
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.flashcard_metadata, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Cached embeddings to {cache_file}")
        except Exception as e:
            self.logger.warning(f"Failed to cache embeddings: {e}")
        
        self.logger.info(f"Created {len(self.embeddings)} embeddings with dimension {self.embeddings.shape[1]}")
        return self.embeddings
    
    def build_vector_index(self, embeddings: Optional[np.ndarray] = None) -> faiss.Index:
        """
        Build FAISS index for fast similarity search.
        
        Args:
            embeddings: Embeddings array (uses self.embeddings if not provided)
            
        Returns:
            FAISS index
        """
        if embeddings is None:
            embeddings = self.embeddings
        
        if embeddings is None:
            raise ValueError("No embeddings available. Call create_embeddings() first.")
        
        self.logger.info("Building FAISS index for similarity search...")
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.index.add(embeddings.astype(np.float32))
        
        self.logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
        return self.index
    
    def find_similar_flashcards(self, query_text: str, k: int = 10) -> List[Dict[str, Any]]:
        """
        Find flashcards similar to a query text.
        
        Args:
            query_text: Text to search for
            k: Number of similar flashcards to return
            
        Returns:
            List of similar flashcard information with similarity scores
        """
        if self.model is None:
            self._load_model()
        
        if self.index is None:
            self.build_vector_index()
        
        # Create embedding for query
        query_embedding = self.model.encode([query_text])
        faiss.normalize_L2(query_embedding)
        
        # Search for similar vectors
        similarities, indices = self.index.search(query_embedding.astype(np.float32), k)
        
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if idx < len(self.flashcard_metadata):
                result = self.flashcard_metadata[idx].copy()
                result['similarity'] = float(similarity)
                result['rank'] = i + 1
                results.append(result)
        
        return results
    
    def compute_similarity_matrix(self, sample_size: Optional[int] = None) -> np.ndarray:
        """
        Compute pairwise similarity matrix for all flashcards.
        
        Args:
            sample_size: Limit computation to a sample of flashcards (for performance)
            
        Returns:
            Similarity matrix
        """
        if self.embeddings is None:
            raise ValueError("No embeddings available. Call create_embeddings() first.")
        
        embeddings = self.embeddings
        if sample_size and sample_size < len(embeddings):
            self.logger.info(f"Computing similarity matrix for sample of {sample_size} flashcards")
            indices = np.random.choice(len(embeddings), sample_size, replace=False)
            embeddings = embeddings[indices]
        else:
            self.logger.info(f"Computing similarity matrix for all {len(embeddings)} flashcards")
        
        # Normalize for cosine similarity
        normalized_embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        # Compute similarity matrix
        similarity_matrix = np.dot(normalized_embeddings, normalized_embeddings.T)
        
        return similarity_matrix
    
    def find_outliers(self, threshold: float = 0.1) -> List[Dict[str, Any]]:
        """
        Find flashcards that are outliers (dissimilar to all others).
        
        Args:
            threshold: Similarity threshold below which cards are considered outliers
            
        Returns:
            List of outlier flashcard information
        """
        if self.embeddings is None:
            raise ValueError("No embeddings available. Call create_embeddings() first.")
        
        self.logger.info("Finding outlier flashcards...")
        
        # Compute average similarity for each flashcard
        similarity_matrix = self.compute_similarity_matrix()
        
        # Exclude self-similarity (diagonal)
        np.fill_diagonal(similarity_matrix, 0)
        
        # Calculate average similarity for each flashcard
        avg_similarities = np.mean(similarity_matrix, axis=1)
        
        # Find outliers
        outlier_indices = np.where(avg_similarities < threshold)[0]
        
        outliers = []
        for idx in outlier_indices:
            if idx < len(self.flashcard_metadata):
                outlier = self.flashcard_metadata[idx].copy()
                outlier['avg_similarity'] = float(avg_similarities[idx])
                outliers.append(outlier)
        
        # Sort by average similarity (lowest first)
        outliers.sort(key=lambda x: x['avg_similarity'])
        
        self.logger.info(f"Found {len(outliers)} outlier flashcards")
        return outliers
    
    def get_embedding_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the embeddings.
        
        Returns:
            Dictionary with embedding statistics
        """
        if self.embeddings is None:
            return {}
        
        stats = {
            'total_flashcards': len(self.embeddings),
            'embedding_dimension': self.embeddings.shape[1],
            'model_name': self.model_name,
            'mean_norm': float(np.mean(np.linalg.norm(self.embeddings, axis=1))),
            'std_norm': float(np.std(np.linalg.norm(self.embeddings, axis=1))),
        }
        
        # Deck distribution
        if self.flashcard_metadata:
            deck_counts = {}
            for metadata in self.flashcard_metadata:
                deck = metadata.get('deck_name', 'Unknown')
                deck_counts[deck] = deck_counts.get(deck, 0) + 1
            stats['deck_distribution'] = deck_counts
        
        return stats
    
    def save_index(self, filepath: str):
        """Save FAISS index to file."""
        if self.index is not None:
            faiss.write_index(self.index, filepath)
            self.logger.info(f"Saved FAISS index to {filepath}")
    
    def load_index(self, filepath: str):
        """Load FAISS index from file."""
        if Path(filepath).exists():
            self.index = faiss.read_index(filepath)
            self.logger.info(f"Loaded FAISS index from {filepath}")
        else:
            raise FileNotFoundError(f"Index file not found: {filepath}")
    
    def create_3d_sphere_projection(self, method: str = "umap", random_state: int = 42) -> Dict[str, Any]:
        """
        Create 3D coordinates for flashcards and project them onto a sphere surface.
        
        Args:
            method: Dimensionality reduction method ('umap', 'tsne', or 'pca')
            random_state: Random state for reproducible results
            
        Returns:
            Dictionary containing 3D coordinates, sphere coordinates, and metadata
        """
        if self.embeddings is None or self.flashcard_metadata is None:
            raise ValueError("Embeddings must be created before 3D projection")
        
        self.logger.info(f"Creating 3D projection using {method.upper()}")
        
        # Reduce dimensions to 3D
        if method.lower() == "umap":
            reducer = umap.UMAP(n_components=3, random_state=random_state, n_neighbors=15, min_dist=0.1)
        elif method.lower() == "tsne":
            reducer = TSNE(n_components=3, random_state=random_state, perplexity=30, n_iter=1000)
        elif method.lower() == "pca":
            reducer = PCA(n_components=3, random_state=random_state)
        else:
            raise ValueError(f"Unsupported method: {method}. Use 'umap', 'tsne', or 'pca'")
        
        # Fit and transform embeddings to 3D
        coords_3d = reducer.fit_transform(self.embeddings)
        
        # Normalize to unit sphere surface
        norms = np.linalg.norm(coords_3d, axis=1, keepdims=True)
        sphere_coords = coords_3d / norms
        
        # Convert to spherical coordinates (theta, phi, r=1)
        x, y, z = sphere_coords[:, 0], sphere_coords[:, 1], sphere_coords[:, 2]
        theta = np.arctan2(y, x)  # Azimuthal angle
        phi = np.arccos(np.clip(z, -1, 1))  # Polar angle
        
        self.logger.info(f"Created 3D sphere projection for {len(sphere_coords)} flashcards")
        
        return {
            'coords_3d': coords_3d,
            'sphere_coords': sphere_coords,
            'spherical_coords': {
                'theta': theta,
                'phi': phi,
                'x': x,
                'y': y, 
                'z': z
            },
            'metadata': self.flashcard_metadata,
            'method': method,
            'explained_variance': getattr(reducer, 'explained_variance_ratio_', None) if method == 'pca' else None
        }