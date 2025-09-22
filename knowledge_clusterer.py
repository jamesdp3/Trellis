"""
Knowledge Clustering Module
Identifies knowledge clusters, patterns, and missing connections in flashcard data.
"""

import numpy as np
import pandas as pd
import logging
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Set
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import umap
import networkx as nx
from collections import defaultdict, Counter
import pickle
import os

class KnowledgeClusterer:
    """Analyzes knowledge clusters and identifies missing connections."""
    
    def __init__(self, min_cluster_size: int = 5, eps: float = 0.3):
        """
        Initialize knowledge clusterer.
        
        Args:
            min_cluster_size: Minimum size for HDBSCAN clusters
            eps: Epsilon parameter for DBSCAN clustering
        """
        self.min_cluster_size = min_cluster_size
        self.eps = eps
        self.logger = logging.getLogger(__name__)
        
        self.clusters = None
        self.cluster_labels = None
        self.embeddings = None
        self.flashcard_metadata = None
        self.knowledge_graph = None
        
    def analyze_clusters(self, embeddings: np.ndarray, 
                        flashcards: List[Dict[str, Any]],
                        method: str = "kmeans") -> Dict[str, Any]:
        """
        Perform clustering analysis on flashcard embeddings.
        
        Args:
            embeddings: Vector embeddings of flashcards
            flashcards: List of flashcard dictionaries
            method: Clustering method ("kmeans", "dbscan", "agglomerative")
            
        Returns:
            Dictionary containing cluster analysis results
        """
        self.embeddings = embeddings
        self.flashcard_metadata = flashcards
        
        self.logger.info(f"Performing {method} clustering on {len(embeddings)} flashcards...")
        
        # Reduce dimensionality for better clustering
        reduced_embeddings = self._reduce_dimensionality(embeddings)
        
        # Standardize embeddings
        scaler = StandardScaler()
        reduced_embeddings = scaler.fit_transform(reduced_embeddings)
        
        # Perform clustering
        if method == "kmeans":
            # Estimate optimal number of clusters
            n_clusters = min(50, max(5, len(embeddings) // 20))
            clusterer = KMeans(n_clusters=n_clusters, random_state=42)
        elif method == "dbscan":
            clusterer = DBSCAN(eps=self.eps, min_samples=self.min_cluster_size)
        elif method == "agglomerative":
            # Estimate optimal number of clusters
            n_clusters = min(50, max(5, len(embeddings) // 20))
            clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        
        self.cluster_labels = clusterer.fit_predict(reduced_embeddings)
        
        # Analyze clusters
        cluster_analysis = self._analyze_cluster_results()
        
        # Create knowledge graph
        self.knowledge_graph = self._build_knowledge_graph()
        
        self.clusters = {
            'method': method,
            'labels': self.cluster_labels.tolist(),
            'analysis': cluster_analysis,
            'reduced_embeddings': reduced_embeddings,
            'knowledge_graph': self.knowledge_graph
        }
        
        self.logger.info(f"Found {len(set(self.cluster_labels)) - (1 if -1 in self.cluster_labels else 0)} clusters")
        return self.clusters
    
    def _reduce_dimensionality(self, embeddings: np.ndarray, 
                              target_dim: int = 50) -> np.ndarray:
        """
        Reduce dimensionality of embeddings for better clustering.
        
        Args:
            embeddings: High-dimensional embeddings
            target_dim: Target dimensionality
            
        Returns:
            Reduced dimensionality embeddings
        """
        if embeddings.shape[1] <= target_dim:
            return embeddings
        
        self.logger.info(f"Reducing dimensionality from {embeddings.shape[1]} to {target_dim}")
        
        # Use PCA for initial reduction
        pca = PCA(n_components=target_dim, random_state=42)
        reduced_embeddings = pca.fit_transform(embeddings)
        
        self.logger.info(f"PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")
        return reduced_embeddings
    
    def _analyze_cluster_results(self) -> Dict[str, Any]:
        """
        Analyze clustering results and extract insights.
        
        Returns:
            Dictionary with cluster analysis
        """
        unique_labels = set(self.cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(self.cluster_labels).count(-1)
        
        cluster_info = {}
        cluster_topics = {}
        
        for cluster_id in unique_labels:
            if cluster_id == -1:  # Noise points
                continue
                
            # Get flashcards in this cluster
            cluster_mask = np.array(self.cluster_labels) == cluster_id
            cluster_flashcards = [fc for i, fc in enumerate(self.flashcard_metadata) if cluster_mask[i]]
            
            # Analyze cluster characteristics
            cluster_analysis = self._analyze_single_cluster(cluster_flashcards, cluster_id)
            cluster_info[cluster_id] = cluster_analysis
            
            # Extract topics/themes
            topics = self._extract_cluster_topics(cluster_flashcards)
            cluster_topics[cluster_id] = topics
        
        return {
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'cluster_info': cluster_info,
            'cluster_topics': cluster_topics,
            'silhouette_score': self._compute_silhouette_score()
        }
    
    def _analyze_single_cluster(self, flashcards: List[Dict[str, Any]], 
                               cluster_id: int) -> Dict[str, Any]:
        """
        Analyze a single cluster of flashcards.
        
        Args:
            flashcards: Flashcards in the cluster
            cluster_id: Cluster identifier
            
        Returns:
            Dictionary with cluster analysis
        """
        # Deck distribution
        deck_counts = Counter(fc.get('deck_name', 'Unknown') for fc in flashcards)
        
        # Tag analysis
        all_tags = []
        for fc in flashcards:
            all_tags.extend(fc.get('tags', []))
        tag_counts = Counter(all_tags)
        
        # Model distribution
        model_counts = Counter(fc.get('model_name', 'Unknown') for fc in flashcards)
        
        # Content length statistics
        content_lengths = [len(fc.get('content', '')) for fc in flashcards]
        
        return {
            'size': len(flashcards),
            'deck_distribution': dict(deck_counts.most_common(10)),
            'top_tags': dict(tag_counts.most_common(10)),
            'model_distribution': dict(model_counts),
            'avg_content_length': np.mean(content_lengths) if content_lengths else 0,
            'sample_flashcards': flashcards[:5]  # Sample for inspection
        }
    
    def _extract_cluster_topics(self, flashcards: List[Dict[str, Any]]) -> List[str]:
        """
        Extract main topics/themes from a cluster of flashcards.
        
        Args:
            flashcards: Flashcards in the cluster
            
        Returns:
            List of identified topics
        """
        # Simple topic extraction based on common words and tags
        all_text = []
        all_tags = []
        
        for fc in flashcards:
            content = fc.get('content', '')
            if content:
                all_text.append(content.lower())
            all_tags.extend(fc.get('tags', []))
        
        # Extract topics from tags
        tag_topics = [tag for tag, count in Counter(all_tags).most_common(5) if count >= 2]
        
        # Simple keyword extraction from content
        if all_text:
            combined_text = ' '.join(all_text)
            # Remove common words and extract meaningful terms
            words = combined_text.split()
            word_counts = Counter(word for word in words if len(word) > 3)
            content_topics = [word for word, count in word_counts.most_common(5) if count >= 2]
        else:
            content_topics = []
        
        return tag_topics + content_topics
    
    def _compute_silhouette_score(self) -> float:
        """
        Compute silhouette score for clustering quality.
        
        Returns:
            Silhouette score
        """
        try:
            from sklearn.metrics import silhouette_score
            if len(set(self.cluster_labels)) > 1:
                return silhouette_score(self.embeddings, self.cluster_labels)
        except Exception as e:
            self.logger.warning(f"Failed to compute silhouette score: {e}")
        return 0.0
    
    def _build_knowledge_graph(self) -> Dict[str, Any]:
        """
        Build a knowledge graph showing relationships between clusters.
        
        Returns:
            Knowledge graph representation
        """
        self.logger.info("Building knowledge graph...")
        
        G = nx.Graph()
        
        # Add cluster nodes
        unique_clusters = set(self.cluster_labels)
        if -1 in unique_clusters:
            unique_clusters.remove(-1)  # Remove noise cluster
        
        for cluster_id in unique_clusters:
            cluster_mask = np.array(self.cluster_labels) == cluster_id
            cluster_flashcards = [fc for i, fc in enumerate(self.flashcard_metadata) if cluster_mask[i]]
            
            # Node attributes
            G.add_node(cluster_id, 
                      size=len(cluster_flashcards),
                      decks=list(set(fc.get('deck_name', 'Unknown') for fc in cluster_flashcards)),
                      tags=list(set(tag for fc in cluster_flashcards for tag in fc.get('tags', []))))
        
        # Add edges based on shared characteristics
        clusters_list = list(unique_clusters)
        for i, cluster1 in enumerate(clusters_list):
            for cluster2 in clusters_list[i+1:]:
                similarity = self._compute_cluster_similarity(cluster1, cluster2)
                if similarity > 0.1:  # Threshold for connection
                    G.add_edge(cluster1, cluster2, weight=similarity)
        
        # Convert to serializable format
        graph_data = {
            'nodes': [{'id': node, **data} for node, data in G.nodes(data=True)],
            'edges': [{'source': u, 'target': v, 'weight': data['weight']} 
                     for u, v, data in G.edges(data=True)]
        }
        
        return graph_data
    
    def _compute_cluster_similarity(self, cluster1: int, cluster2: int) -> float:
        """
        Compute similarity between two clusters.
        
        Args:
            cluster1: First cluster ID
            cluster2: Second cluster ID
            
        Returns:
            Similarity score between clusters
        """
        # Get flashcards for each cluster
        mask1 = np.array(self.cluster_labels) == cluster1
        mask2 = np.array(self.cluster_labels) == cluster2
        
        flashcards1 = [fc for i, fc in enumerate(self.flashcard_metadata) if mask1[i]]
        flashcards2 = [fc for i, fc in enumerate(self.flashcard_metadata) if mask2[i]]
        
        # Compute similarity based on shared decks and tags
        decks1 = set(fc.get('deck_name', 'Unknown') for fc in flashcards1)
        decks2 = set(fc.get('deck_name', 'Unknown') for fc in flashcards2)
        
        tags1 = set(tag for fc in flashcards1 for tag in fc.get('tags', []))
        tags2 = set(tag for fc in flashcards2 for tag in fc.get('tags', []))
        
        # Jaccard similarity for decks and tags
        deck_similarity = len(decks1 & decks2) / len(decks1 | decks2) if decks1 | decks2 else 0
        tag_similarity = len(tags1 & tags2) / len(tags1 | tags2) if tags1 | tags2 else 0
        
        # Weighted combination
        return 0.6 * deck_similarity + 0.4 * tag_similarity
    
    def find_missing_connections(self, clusters: Dict[str, Any], 
                                flashcards: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Identify missing connections and knowledge gaps.
        
        Args:
            clusters: Cluster analysis results
            flashcards: List of flashcard dictionaries
            
        Returns:
            Dictionary with missing connections analysis
        """
        self.logger.info("Identifying missing connections...")
        
        missing_connections = {
            'isolated_clusters': self._find_isolated_clusters(),
            'bridge_opportunities': self._find_bridge_opportunities(),
            'knowledge_gaps': self._identify_knowledge_gaps(),
            'recommended_connections': self._recommend_connections()
        }
        
        return missing_connections
    
    def _find_isolated_clusters(self) -> List[Dict[str, Any]]:
        """
        Find clusters that are isolated (few connections to other clusters).
        
        Returns:
            List of isolated cluster information
        """
        if not self.knowledge_graph:
            return []
        
        isolated_clusters = []
        
        for node in self.knowledge_graph['nodes']:
            cluster_id = node['id']
            
            # Count connections
            connections = sum(1 for edge in self.knowledge_graph['edges'] 
                            if edge['source'] == cluster_id or edge['target'] == cluster_id)
            
            if connections <= 1:  # Isolated or barely connected
                isolated_clusters.append({
                    'cluster_id': cluster_id,
                    'size': node['size'],
                    'decks': node['decks'],
                    'tags': node['tags'],
                    'connections': connections
                })
        
        return sorted(isolated_clusters, key=lambda x: x['size'], reverse=True)
    
    def _find_bridge_opportunities(self) -> List[Dict[str, Any]]:
        """
        Find opportunities to create bridges between disconnected clusters.
        
        Returns:
            List of bridge opportunities
        """
        if not self.knowledge_graph or not self.embeddings.any():
            return []
        
        bridge_opportunities = []
        
        # Find pairs of clusters that are not connected but could be
        clusters_list = [node['id'] for node in self.knowledge_graph['nodes']]
        connected_pairs = set()
        
        for edge in self.knowledge_graph['edges']:
            connected_pairs.add((min(edge['source'], edge['target']), 
                               max(edge['source'], edge['target'])))
        
        for i, cluster1 in enumerate(clusters_list):
            for cluster2 in clusters_list[i+1:]:
                pair = (min(cluster1, cluster2), max(cluster1, cluster2))
                
                if pair not in connected_pairs:
                    # Check if they should be connected
                    similarity = self._compute_cluster_similarity(cluster1, cluster2)
                    
                    if 0.05 < similarity < 0.1:  # Potential bridge opportunity
                        bridge_opportunities.append({
                            'cluster1': cluster1,
                            'cluster2': cluster2,
                            'similarity': similarity,
                            'reason': 'Moderate similarity but not connected'
                        })
        
        return sorted(bridge_opportunities, key=lambda x: x['similarity'], reverse=True)[:10]
    
    def _identify_knowledge_gaps(self) -> List[Dict[str, Any]]:
        """
        Identify potential knowledge gaps based on cluster analysis.
        
        Returns:
            List of identified knowledge gaps
        """
        gaps = []
        
        if not self.clusters or 'analysis' not in self.clusters:
            return gaps
        
        cluster_info = self.clusters['analysis']['cluster_info']
        
        # Look for gaps in deck coverage
        all_decks = set()
        for cluster_data in cluster_info.values():
            all_decks.update(cluster_data['deck_distribution'].keys())
        
        # Find decks that appear in very few clusters
        deck_cluster_count = defaultdict(int)
        for cluster_data in cluster_info.values():
            for deck in cluster_data['deck_distribution'].keys():
                deck_cluster_count[deck] += 1
        
        isolated_decks = [deck for deck, count in deck_cluster_count.items() if count == 1]
        
        for deck in isolated_decks:
            gaps.append({
                'type': 'isolated_deck',
                'deck': deck,
                'description': f"Deck '{deck}' appears in only one cluster, may lack connections"
            })
        
        # Look for tag combinations that don't exist
        all_tags = set()
        for cluster_data in cluster_info.values():
            all_tags.update(cluster_data['top_tags'].keys())
        
        # This is a simplified gap identification - in practice, you might use more sophisticated methods
        if len(all_tags) > 10:
            gaps.append({
                'type': 'tag_diversity',
                'description': f"High tag diversity ({len(all_tags)} unique tags) suggests potential for more specific clustering"
            })
        
        return gaps
    
    def _recommend_connections(self) -> List[Dict[str, Any]]:
        """
        Recommend new connections or flashcards to create.
        
        Returns:
            List of connection recommendations
        """
        recommendations = []
        
        # Recommend connections between isolated clusters
        isolated = self._find_isolated_clusters()
        if len(isolated) >= 2:
            for i, cluster1 in enumerate(isolated[:3]):
                for cluster2 in isolated[i+1:4]:
                    shared_decks = set(cluster1['decks']) & set(cluster2['decks'])
                    shared_tags = set(cluster1['tags']) & set(cluster2['tags'])
                    
                    if shared_decks or shared_tags:
                        recommendations.append({
                            'type': 'connect_isolated_clusters',
                            'cluster1': cluster1['cluster_id'],
                            'cluster2': cluster2['cluster_id'],
                            'shared_decks': list(shared_decks),
                            'shared_tags': list(shared_tags),
                            'suggestion': f"Create flashcards connecting concepts from these isolated clusters"
                        })
        
        # Recommend filling knowledge gaps
        gaps = self._identify_knowledge_gaps()
        for gap in gaps[:5]:
            if gap['type'] == 'isolated_deck':
                recommendations.append({
                    'type': 'expand_deck_connections',
                    'deck': gap['deck'],
                    'suggestion': f"Create flashcards that connect '{gap['deck']}' concepts to other topics"
                })
        
        return recommendations
    
    def save_results(self, clusters: Dict[str, Any], 
                    missing_connections: Dict[str, Any],
                    output_dir: Path):
        """
        Save clustering and analysis results to files.
        
        Args:
            clusters: Cluster analysis results
            missing_connections: Missing connections analysis
            output_dir: Output directory
        """
        self.logger.info(f"Saving results to {output_dir}")
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {str(k): convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        # Save cluster analysis
        with open(output_dir / "cluster_analysis.json", 'w', encoding='utf-8') as f:
            # Convert numpy arrays to lists for JSON serialization
            clusters_copy = clusters.copy()
            if 'reduced_embeddings' in clusters_copy:
                del clusters_copy['reduced_embeddings']  # Too large for JSON
            clusters_copy = convert_numpy_types(clusters_copy)
            json.dump(clusters_copy, f, indent=2, ensure_ascii=False)
        
        # Save missing connections
        with open(output_dir / "missing_connections.json", 'w', encoding='utf-8') as f:
            missing_connections_copy = convert_numpy_types(missing_connections)
            json.dump(missing_connections_copy, f, indent=2, ensure_ascii=False)
        
        # Save embeddings and labels as pickle
        if self.embeddings is not None and self.cluster_labels is not None:
            with open(output_dir / "embeddings_and_labels.pkl", 'wb') as f:
                pickle.dump({
                    'embeddings': self.embeddings,
                    'cluster_labels': self.cluster_labels,
                    'flashcard_metadata': self.flashcard_metadata
                }, f)
        
        # Create summary report
        self._create_summary_report(clusters_copy, missing_connections_copy, output_dir)
    
    def _create_summary_report(self, clusters: Dict[str, Any], 
                              missing_connections: Dict[str, Any],
                              output_dir: Path):
        """
        Create a human-readable summary report.
        
        Args:
            clusters: Cluster analysis results
            missing_connections: Missing connections analysis
            output_dir: Output directory
        """
        report_lines = [
            "# Anki Knowledge Analysis Report",
            "",
            f"## Clustering Summary",
            f"- Method: {clusters.get('method', 'Unknown')}",
            f"- Total flashcards: {len(self.flashcard_metadata) if self.flashcard_metadata else 0}",
            f"- Number of clusters: {clusters.get('analysis', {}).get('n_clusters', 0)}",
            f"- Noise points: {clusters.get('analysis', {}).get('n_noise', 0)}",
            f"- Silhouette score: {clusters.get('analysis', {}).get('silhouette_score', 0):.3f}",
            "",
            "## Top Clusters by Size",
        ]
        
        # Add cluster information
        if 'analysis' in clusters and 'cluster_info' in clusters['analysis']:
            cluster_info = clusters['analysis']['cluster_info']
            sorted_clusters = sorted(cluster_info.items(), 
                                   key=lambda x: x[1]['size'], reverse=True)
            
            for cluster_id, info in sorted_clusters[:10]:
                report_lines.extend([
                    f"### Cluster {cluster_id}",
                    f"- Size: {info['size']} flashcards",
                    f"- Main decks: {', '.join(list(info['deck_distribution'].keys())[:3])}",
                    f"- Top tags: {', '.join(list(info['top_tags'].keys())[:5])}",
                    ""
                ])
        
        # Add missing connections summary
        report_lines.extend([
            "## Missing Connections Analysis",
            f"- Isolated clusters: {len(missing_connections.get('isolated_clusters', []))}",
            f"- Bridge opportunities: {len(missing_connections.get('bridge_opportunities', []))}",
            f"- Knowledge gaps identified: {len(missing_connections.get('knowledge_gaps', []))}",
            f"- Recommendations: {len(missing_connections.get('recommended_connections', []))}",
            ""
        ])
        
        # Add recommendations
        recommendations = missing_connections.get('recommended_connections', [])
        if recommendations:
            report_lines.extend([
                "## Top Recommendations",
                ""
            ])
            for i, rec in enumerate(recommendations[:5], 1):
                report_lines.append(f"{i}. {rec.get('suggestion', 'No suggestion available')}")
        
        # Write report
        with open(output_dir / "analysis_report.md", 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))