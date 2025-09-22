"""
Web Interface Module
Provides interactive visualization of knowledge clusters and analysis results.
"""

import dash
from dash import dcc, html, Input, Output, State, callback, dash_table
import dash.dependencies
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional
import dash_bootstrap_components as dbc
from sklearn.manifold import TSNE
import umap
import networkx as nx

class WebInterface:
    """Interactive web interface for knowledge analysis visualization."""
    
    def __init__(self, clusters: Dict[str, Any], 
                 missing_connections: Dict[str, Any],
                 flashcards: List[Dict[str, Any]],
                 vector_analyzer: Optional[Any] = None,
                 port: int = 8050):
        """
        Initialize web interface.
        
        Args:
            clusters: Cluster analysis results
            missing_connections: Missing connections analysis
            flashcards: List of flashcard dictionaries
            vector_analyzer: VectorAnalyzer instance for 3D visualizations
            port: Port to run the web server on
        """
        self.clusters = clusters
        self.missing_connections = missing_connections
        self.flashcards = flashcards
        self.vector_analyzer = vector_analyzer
        self.port = port
        self.logger = logging.getLogger(__name__)
        
        # Initialize Dash app
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.app.title = "Anki Knowledge Assistant"
        
        # Setup layout and callbacks
        self._setup_layout()
        self._setup_callbacks()
    
    def _setup_layout(self):
        """Setup the web interface layout."""
        self.app.layout = dbc.Container([
            dbc.Row([
                dbc.Col([
                    html.H1("🧠 Anki Knowledge Assistant", className="text-center mb-4"),
                    html.P("Analyze your flashcard knowledge clusters and discover missing connections.", 
                          className="text-center text-muted mb-4")
                ])
            ]),
            
            # Navigation tabs
            dbc.Row([
                dbc.Col([
                    dbc.Tabs([
                        dbc.Tab(label="📊 Overview", tab_id="overview"),
                        dbc.Tab(label="🎯 Clusters", tab_id="clusters"),
                        dbc.Tab(label="🌐 3D Sphere", tab_id="sphere"),
                        dbc.Tab(label="🔗 Connections", tab_id="connections"),
                        dbc.Tab(label="💡 Recommendations", tab_id="recommendations"),
                        dbc.Tab(label="🔍 Search", tab_id="search"),
                        dbc.Tab(label="📚 Cards", tab_id="cards")
                    ], id="tabs", active_tab="overview")
                ])
            ], className="mb-4"),
            
            # Content area
            dbc.Row([
                dbc.Col([
                    html.Div(id="tab-content")
                ])
            ])
        ], fluid=True)
    
    def _setup_callbacks(self):
        """Setup Dash callbacks for interactivity."""
        
        @self.app.callback(
            Output("tab-content", "children"),
            Input("tabs", "active_tab")
        )
        def render_tab_content(active_tab):
            if active_tab == "overview":
                return self._create_overview_tab()
            elif active_tab == "clusters":
                return self._create_clusters_tab()
            elif active_tab == "sphere":
                return self._create_sphere_tab()
            elif active_tab == "connections":
                return self._create_connections_tab()
            elif active_tab == "recommendations":
                return self._create_recommendations_tab()
            elif active_tab == "search":
                return self._create_search_tab()
            elif active_tab == "cards":
                return self._create_cards_tab()
            return html.Div("Select a tab to view content.")
    
    def _create_overview_tab(self) -> html.Div:
        """Create overview tab content."""
        # Calculate statistics
        n_flashcards = len(self.flashcards)
        n_clusters = self.clusters.get('analysis', {}).get('n_clusters', 0)
        n_noise = self.clusters.get('analysis', {}).get('n_noise', 0)
        silhouette_score = self.clusters.get('analysis', {}).get('silhouette_score', 0)
        
        # Deck distribution
        deck_counts = {}
        for fc in self.flashcards:
            deck = fc.get('deck_name', 'Unknown')
            deck_counts[deck] = deck_counts.get(deck, 0) + 1
        
        deck_df = pd.DataFrame(list(deck_counts.items()), columns=['Deck', 'Count'])
        deck_fig = px.bar(deck_df.head(10), x='Count', y='Deck', orientation='h',
                         title="Top 10 Decks by Flashcard Count")
        deck_fig.update_layout(height=400)
        
        # Cluster size distribution
        if 'analysis' in self.clusters and 'cluster_info' in self.clusters['analysis']:
            cluster_sizes = [info['size'] for info in self.clusters['analysis']['cluster_info'].values()]
            cluster_size_fig = px.histogram(x=cluster_sizes, nbins=20,
                                          title="Cluster Size Distribution")
            cluster_size_fig.update_layout(height=400)
        else:
            cluster_size_fig = go.Figure()
        
        return html.Div([
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(f"{n_flashcards:,}", className="card-title text-primary"),
                            html.P("Total Flashcards", className="card-text")
                        ])
                    ])
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(f"{n_clusters}", className="card-title text-success"),
                            html.P("Knowledge Clusters", className="card-text")
                        ])
                    ])
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(f"{n_noise}", className="card-title text-warning"),
                            html.P("Unclustered Cards", className="card-text")
                        ])
                    ])
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(f"{silhouette_score:.3f}", className="card-title text-info"),
                            html.P("Clustering Quality", className="card-text")
                        ])
                    ])
                ], width=3)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dcc.Graph(figure=deck_fig)
                ], width=6),
                dbc.Col([
                    dcc.Graph(figure=cluster_size_fig)
                ], width=6)
            ])
        ])
    
    def _create_clusters_tab(self) -> html.Div:
        """Create clusters visualization tab."""
        # Create cluster visualization
        cluster_viz = self._create_cluster_visualization()
        
        # Create cluster details table
        cluster_table = self._create_cluster_table()
        
        return html.Div([
            dbc.Row([
                dbc.Col([
                    html.H3("Knowledge Clusters Visualization"),
                    html.P("Interactive 2D visualization of your knowledge clusters. "
                          "Each point represents a flashcard, colored by cluster."),
                    dcc.Graph(figure=cluster_viz, style={'height': '600px'})
                ])
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    html.H3("Cluster Details"),
                    cluster_table
                ])
            ])
        ])
    
    def _create_cluster_visualization(self) -> go.Figure:
        """Create 2D visualization of clusters."""
        if 'reduced_embeddings' not in self.clusters:
            # Create TSNE visualization if not available
            if hasattr(self, 'embeddings') and self.embeddings is not None:
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(self.embeddings)//4))
                embeddings_2d = tsne.fit_transform(self.embeddings)
            else:
                # Create dummy data
                embeddings_2d = np.random.randn(len(self.flashcards), 2)
        else:
            # Use existing reduced embeddings and further reduce to 2D if needed
            reduced_emb = self.clusters['reduced_embeddings']
            if reduced_emb.shape[1] > 2:
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(reduced_emb)//4))
                embeddings_2d = tsne.fit_transform(reduced_emb)
            else:
                embeddings_2d = reduced_emb
        
        # Create DataFrame for plotting
        df = pd.DataFrame({
            'x': embeddings_2d[:, 0],
            'y': embeddings_2d[:, 1],
            'cluster': self.clusters.get('labels', [-1] * len(self.flashcards)),
            'deck': [fc.get('deck_name', 'Unknown') for fc in self.flashcards],
            'content': [fc.get('content', '')[:100] + '...' if len(fc.get('content', '')) > 100 
                       else fc.get('content', '') for fc in self.flashcards]
        })
        
        # Create scatter plot
        fig = px.scatter(df, x='x', y='y', color='cluster', 
                        hover_data=['deck', 'content'],
                        title="Knowledge Clusters in 2D Space",
                        color_continuous_scale='viridis')
        
        fig.update_layout(
            xaxis_title="Dimension 1",
            yaxis_title="Dimension 2",
            showlegend=True
        )
        
        return fig
    
    def _create_cluster_table(self) -> dash_table.DataTable:
        """Create cluster details table."""
        if 'analysis' not in self.clusters or 'cluster_info' not in self.clusters['analysis']:
            return html.Div("No cluster information available.")
        
        cluster_info = self.clusters['analysis']['cluster_info']
        
        table_data = []
        for cluster_id, info in cluster_info.items():
            table_data.append({
                'Cluster ID': cluster_id,
                'Size': info['size'],
                'Main Decks': ', '.join(list(info['deck_distribution'].keys())[:3]),
                'Top Tags': ', '.join(list(info['top_tags'].keys())[:5]),
                'Avg Content Length': f"{info['avg_content_length']:.0f}"
            })
        
        return dash_table.DataTable(
            data=table_data,
            columns=[{"name": col, "id": col} for col in table_data[0].keys() if table_data],
            style_cell={'textAlign': 'left'},
            style_data={'whiteSpace': 'normal', 'height': 'auto'},
            page_size=10,
            sort_action="native"
        )
    
    def _create_connections_tab(self) -> html.Div:
        """Create connections analysis tab."""
        # Knowledge graph visualization
        graph_fig = self._create_knowledge_graph()
        
        # Isolated clusters
        isolated_clusters = self.missing_connections.get('isolated_clusters', [])
        
        return html.Div([
            dbc.Row([
                dbc.Col([
                    html.H3("Knowledge Graph"),
                    html.P("Network visualization showing connections between knowledge clusters."),
                    dcc.Graph(figure=graph_fig, style={'height': '600px'})
                ])
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    html.H3("Isolated Clusters"),
                    html.P(f"Found {len(isolated_clusters)} clusters with few connections to others."),
                    self._create_isolated_clusters_cards(isolated_clusters)
                ])
            ])
        ])
    
    def _create_knowledge_graph(self) -> go.Figure:
        """Create knowledge graph visualization."""
        if 'knowledge_graph' not in self.clusters:
            return go.Figure().add_annotation(text="No knowledge graph data available")
        
        graph_data = self.clusters['knowledge_graph']
        nodes = graph_data.get('nodes', [])
        edges = graph_data.get('edges', [])
        
        if not nodes:
            return go.Figure().add_annotation(text="No nodes in knowledge graph")
        
        # Create networkx graph for layout
        G = nx.Graph()
        for node in nodes:
            G.add_node(node['id'], **node)
        for edge in edges:
            G.add_edge(edge['source'], edge['target'], weight=edge['weight'])
        
        # Calculate layout
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # Create edge traces
        edge_x = []
        edge_y = []
        for edge in edges:
            x0, y0 = pos[edge['source']]
            x1, y1 = pos[edge['target']]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(x=edge_x, y=edge_y,
                               line=dict(width=0.5, color='#888'),
                               hoverinfo='none',
                               mode='lines')
        
        # Create node traces
        node_x = []
        node_y = []
        node_text = []
        node_size = []
        
        for node in nodes:
            x, y = pos[node['id']]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"Cluster {node['id']}<br>Size: {node['size']}<br>Decks: {', '.join(node['decks'][:3])}")
            node_size.append(max(10, min(50, node['size'])))
        
        node_trace = go.Scatter(x=node_x, y=node_y,
                               mode='markers+text',
                               hoverinfo='text',
                               text=[f"C{node['id']}" for node in nodes],
                               hovertext=node_text,
                               marker=dict(size=node_size,
                                         color='lightblue',
                                         line=dict(width=2, color='darkblue')))
        
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='Knowledge Cluster Network',
                           titlefont_size=16,
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=40),
                           annotations=[ dict(
                               text="Node size represents cluster size",
                               showarrow=False,
                               xref="paper", yref="paper",
                               x=0.005, y=-0.002,
                               xanchor="left", yanchor="bottom",
                               font=dict(color="#888", size=12)
                           )],
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
        
        return fig
    
    def _create_isolated_clusters_cards(self, isolated_clusters: List[Dict]) -> html.Div:
        """Create cards for isolated clusters."""
        if not isolated_clusters:
            return html.P("No isolated clusters found.")
        
        cards = []
        for cluster in isolated_clusters[:6]:  # Show top 6
            card = dbc.Card([
                dbc.CardBody([
                    html.H5(f"Cluster {cluster['cluster_id']}", className="card-title"),
                    html.P(f"Size: {cluster['size']} flashcards", className="card-text"),
                    html.P(f"Decks: {', '.join(cluster['decks'][:3])}", className="card-text"),
                    html.P(f"Connections: {cluster['connections']}", className="card-text text-warning")
                ])
            ], className="mb-2")
            cards.append(card)
        
        return html.Div(cards)
    
    def _create_recommendations_tab(self) -> html.Div:
        """Create recommendations tab."""
        recommendations = self.missing_connections.get('recommended_connections', [])
        bridge_opportunities = self.missing_connections.get('bridge_opportunities', [])
        knowledge_gaps = self.missing_connections.get('knowledge_gaps', [])
        
        return html.Div([
            dbc.Row([
                dbc.Col([
                    html.H3("💡 Recommendations"),
                    html.P("Suggestions to improve your knowledge network and fill gaps."),
                ])
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    html.H4("Connection Recommendations"),
                    self._create_recommendations_cards(recommendations)
                ], width=6),
                dbc.Col([
                    html.H4("Bridge Opportunities"),
                    self._create_bridge_opportunities_cards(bridge_opportunities)
                ], width=6)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    html.H4("Knowledge Gaps"),
                    self._create_knowledge_gaps_cards(knowledge_gaps)
                ])
            ])
        ])
    
    def _create_recommendations_cards(self, recommendations: List[Dict]) -> html.Div:
        """Create recommendation cards."""
        if not recommendations:
            return html.P("No specific recommendations available.")
        
        cards = []
        for i, rec in enumerate(recommendations[:5]):
            card = dbc.Card([
                dbc.CardBody([
                    html.H6(f"Recommendation {i+1}", className="card-title"),
                    html.P(rec.get('suggestion', 'No suggestion available'), className="card-text"),
                    html.Small(f"Type: {rec.get('type', 'Unknown')}", className="text-muted")
                ])
            ], className="mb-2")
            cards.append(card)
        
        return html.Div(cards)
    
    def _create_bridge_opportunities_cards(self, opportunities: List[Dict]) -> html.Div:
        """Create bridge opportunity cards."""
        if not opportunities:
            return html.P("No bridge opportunities identified.")
        
        cards = []
        for opp in opportunities[:5]:
            card = dbc.Card([
                dbc.CardBody([
                    html.H6(f"Bridge Clusters {opp['cluster1']} ↔ {opp['cluster2']}", className="card-title"),
                    html.P(f"Similarity: {opp['similarity']:.3f}", className="card-text"),
                    html.P(opp.get('reason', ''), className="card-text text-muted")
                ])
            ], className="mb-2")
            cards.append(card)
        
        return html.Div(cards)
    
    def _create_knowledge_gaps_cards(self, gaps: List[Dict]) -> html.Div:
        """Create knowledge gap cards."""
        if not gaps:
            return html.P("No knowledge gaps identified.")
        
        cards = []
        for gap in gaps[:5]:
            card = dbc.Card([
                dbc.CardBody([
                    html.H6(f"Gap: {gap.get('type', 'Unknown')}", className="card-title"),
                    html.P(gap.get('description', 'No description available'), className="card-text")
                ])
            ], className="mb-2")
            cards.append(card)
        
        return html.Div(cards)
    
    def _create_search_tab(self) -> html.Div:
        """Create search and exploration tab."""
        # Perform a simple search to show some results
        sample_results = []
        for i, fc in enumerate(self.flashcards[:10]):  # Show first 10 as sample
            sample_results.append({
                'index': i,
                'deck': fc.get('deck_name', 'Unknown'),
                'content': fc.get('content', '')[:200] + '...' if len(fc.get('content', '')) > 200 else fc.get('content', ''),
                'tags': ', '.join(fc.get('tags', []))
            })
        
        cards = []
        for result in sample_results:
            card = dbc.Card([
                dbc.CardBody([
                    html.H6(f"Deck: {result['deck']}", className="card-title"),
                    html.P(result['content'], className="card-text"),
                    html.Small(f"Tags: {result['tags']}", className="text-muted")
                ])
            ], className="mb-2")
            cards.append(card)
        
        return html.Div([
            dbc.Row([
                dbc.Col([
                    html.H3("🔍 Search & Explore"),
                    html.P("Browse your flashcards and explore your knowledge base."),
                ])
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    html.H5("Sample Flashcards:"),
                    html.Div(cards)
                ])
            ])
        ])
    
    def _create_sphere_tab(self) -> html.Div:
        """Create 3D sphere visualization tab."""
        # Generate the 3D sphere plot directly
        try:
            if self.vector_analyzer:
                fig = self._create_3d_sphere_plot(method="umap", color_by="cluster")
                sphere_content = dcc.Graph(figure=fig, style={'height': '700px'})
            else:
                sphere_content = dbc.Alert("Vector analyzer not available.", color="warning")
        except Exception as e:
            sphere_content = dbc.Alert(
                f"Error generating 3D sphere: {str(e)}",
                color="danger"
            )
        
        return html.Div([
            dbc.Row([
                dbc.Col([
                    html.H3("🌐 3D Sphere Visualization"),
                    html.P("Interactive 3D visualization of your flashcard embeddings projected onto a sphere surface."),
                ])
            ], className="mb-4"),
            
            # Visualization area
            dbc.Row([
                dbc.Col([
                    sphere_content
                ])
            ])
        ])
    
    def _create_3d_sphere_plot(self, method: str = "umap", color_by: str = "cluster") -> go.Figure:
        """Create the 3D sphere visualization plot."""
        try:
            # Generate 3D projection
            projection_data = self.vector_analyzer.create_3d_sphere_projection(method=method)
            
            # Get coordinates
            sphere_coords = projection_data['sphere_coords']
            metadata = projection_data['metadata']
            
            # Prepare color mapping
            if color_by == "cluster":
                # Use cluster labels if available
                colors = []
                cluster_labels = {}
                for i, flashcard in enumerate(self.flashcards):
                    cluster_id = flashcard.get('cluster_id', 0)
                    if cluster_id not in cluster_labels:
                        cluster_labels[cluster_id] = len(cluster_labels)
                    colors.append(cluster_labels[cluster_id])
            elif color_by == "deck":
                # Color by deck name
                deck_names = [meta.get('deck_name', 'Unknown') for meta in metadata]
                unique_decks = list(set(deck_names))
                colors = [unique_decks.index(deck) for deck in deck_names]
            else:  # tags
                # Color by primary tag
                colors = []
                for meta in metadata:
                    tags = meta.get('tags', [])
                    colors.append(hash(tags[0]) % 20 if tags else 0)
            
            # Create hover text
            hover_texts = []
            for i, meta in enumerate(metadata):
                content = meta.get('content', '')[:200] + "..." if len(meta.get('content', '')) > 200 else meta.get('content', '')
                deck = meta.get('deck_name', 'Unknown')
                tags = ', '.join(meta.get('tags', [])[:3])
                hover_text = f"<b>Deck:</b> {deck}<br><b>Tags:</b> {tags}<br><b>Content:</b> {content}"
                hover_texts.append(hover_text)
            
            # Create 3D scatter plot
            fig = go.Figure(data=[
                go.Scatter3d(
                    x=sphere_coords[:, 0],
                    y=sphere_coords[:, 1], 
                    z=sphere_coords[:, 2],
                    mode='markers',
                    marker=dict(
                        size=5,
                        color=colors,
                        colorscale='Viridis',
                        opacity=0.8,
                        colorbar=dict(title=color_by.title())
                    ),
                    text=hover_texts,
                    hovertemplate='%{text}<extra></extra>',
                    name='Flashcards'
                )
            ])
            
            # Add sphere wireframe for reference
            u = np.linspace(0, 2 * np.pi, 50)
            v = np.linspace(0, np.pi, 50)
            x_sphere = np.outer(np.cos(u), np.sin(v))
            y_sphere = np.outer(np.sin(u), np.sin(v))
            z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
            
            fig.add_trace(go.Surface(
                x=x_sphere, y=y_sphere, z=z_sphere,
                opacity=0.1,
                showscale=False,
                colorscale=[[0, 'lightgray'], [1, 'lightgray']],
                name='Sphere'
            ))
            
            # Update layout
            fig.update_layout(
                title=f"3D Knowledge Sphere ({method.upper()} projection)",
                scene=dict(
                    xaxis_title="X",
                    yaxis_title="Y", 
                    zaxis_title="Z",
                    camera=dict(
                        eye=dict(x=1.5, y=1.5, z=1.5)
                    ),
                    aspectmode='cube'
                ),
                height=700,
                margin=dict(l=0, r=0, t=50, b=0)
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Error creating 3D sphere plot: {e}")
            # Return empty figure with error message
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error generating 3D visualization: {str(e)}",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="red")
            )
            return fig
    
    def _create_cards_tab(self) -> html.Div:
        """Create cards visualizer tab with editing capabilities."""
        # Pagination settings
        cards_per_page = 10
        total_cards = len(self.flashcards)
        total_pages = (total_cards + cards_per_page - 1) // cards_per_page
        
        # Create card components for first page
        card_components = []
        for i, flashcard in enumerate(self.flashcards[:cards_per_page]):
            card_id = f"card-{i}"
            
            # Extract content safely
            content = flashcard.get('content', 'No content available')
            deck_name = flashcard.get('deck_name', 'Unknown Deck')
            tags = flashcard.get('tags', [])
            
            # Truncate content for display
            display_content = content[:200] + '...' if len(content) > 200 else content
            
            card = dbc.Card([
                dbc.CardHeader([
                    html.Div([
                        html.H6(f"Card {i+1}", className="mb-0 flex-grow-1")
                    ], className="d-flex justify-content-between align-items-center")
                ]),
                dbc.CardBody([
                    html.H6(f"Deck: {deck_name}", className="card-subtitle mb-2 text-muted"),
                    html.P(display_content, className="card-text", id=f"card-content-{i}"),
                    html.Small(f"Tags: {', '.join(tags) if tags else 'No tags'}", className="text-muted")
                ])
            ], className="mb-3", id=card_id)
            
            card_components.append(card)
        
        return html.Div([
            dbc.Row([
                dbc.Col([
                    html.H3("📚 Flashcard Visualizer"),
                    html.P(f"Browse your {total_cards} flashcards organized by content and tags."),
                ])
            ], className="mb-4"),
            
            # Search and filter controls
            dbc.Row([
                dbc.Col([
                    dbc.InputGroup([
                        dbc.Input(
                            id="cards-search-input", 
                            placeholder="Search flashcards...", 
                            type="text"
                        ),
                        dbc.Button("Search", id="cards-search-btn", color="primary")
                    ])
                ], width=6),
                dbc.Col([
                    dcc.Dropdown(
                        id="deck-filter",
                        options=[{"label": "All Decks", "value": "all"}] + 
                               [{"label": deck, "value": deck} for deck in 
                                set(fc.get('deck_name', 'Unknown') for fc in self.flashcards)],
                        value="all",
                        placeholder="Filter by deck"
                    )
                ], width=6)
            ], className="mb-4"),
            
            # Cards display area
            dbc.Row([
                dbc.Col([
                    html.Div(card_components, id="cards-container")
                ])
            ]),
            
            # Pagination
            dbc.Row([
                dbc.Col([
                    dbc.Pagination(
                        id="cards-pagination",
                        max_value=total_pages,
                        fully_expanded=False,
                        first_last=True,
                        previous_next=True,
                        active_page=1
                    )
                ], className="d-flex justify-content-center mt-4")
            ]),
            

        ])
    
    def run(self, debug: bool = False, host: str = "127.0.0.1"):
        """
        Run the web interface.
        
        Args:
            debug: Enable debug mode
            host: Host to bind to
        """
        self.logger.info(f"Starting web interface on http://{host}:{self.port}")
        self.app.run(debug=debug, host=host, port=self.port)