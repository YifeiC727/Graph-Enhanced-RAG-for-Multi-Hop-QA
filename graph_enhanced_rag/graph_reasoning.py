import networkx as nx
import json
import config
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from collections import defaultdict, deque
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
import spacy

# Import NER
try: 
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    print("spaCy not available")

"""
Graph-based reasoning
This stage applies graph traversal algorithms to identify inference paths relevant to the question.
"""

class GraphReasoner:
    def __init__(self, embedding_model: Optional[str] = None, nlp_model: Optional[str] = None,
                 cache_dir: Optional[str] = None, use_cache: bool = True):
        """
        Initialize the GraphReasoner.

        Args:
            embedding_model: Optional embedding model for semantic similarity scoring
            nlp_model: spaCy model name (default: 'en_core_web_sm')
            cache_dir: Directory to store cache (default: './cache')
            use_cache: Whether to use cache (default: True)
        """
        self.max_path_length = config.MAX_PATH_LENGTH # 2-3 hops
        self.embedding_model_name = embedding_model
        
        # Set up cache directory
        if cache_dir is None:
            # Try to get from __file__ (when running as script)
            try:
                cache_dir = Path(__file__).parent / 'cache'
            except NameError:
                # When running in Jupyter, use current working directory
                cache_dir = Path.cwd() / 'cache'
        else:
            cache_dir = Path(cache_dir)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        
        self.embedding_model = None
        if embedding_model:
            # SentenceTransformer models are cached by the library itself
            # (they download and cache in ~/.cache/torch/sentence_transformers)
            # So we don't need additional caching here
            try:
                self.embedding_model = SentenceTransformer(embedding_model)
            except Exception as e:
                print(f"Could not load embedding model {embedding_model}: {e}")
        
        # Initialize spaCy NER model
        # spaCy models are also cached by the library
        self.nlp = None
        if SPACY_AVAILABLE:
            try:
                model_name = nlp_model or "en_core_web_sm"
                self.nlp = spacy.load(model_name)
            except OSError:
                print(f"spaCy model '{model_name}' not found. Falling back to simple entity extraction.")
    
    def extract_query_entities(self, query: str) -> List[str]:
        """
        Extract entity mentions from the query.

        Args:
            query: The user query string
        
        Returns:
            List of entity names extracted from query
        
        TODO:
        - Use simple keyword matching or NER
        - Or use LLM to extract entities
        - return List of potential entity names
        """

        entities = []

        if self.nlp:
            # Use spaCy NER
            doc = self.nlp(query)
            for ent in doc.ents:
                # Extract PERSON, ORG, GPE (counties / cities), PRODUCT, EVENT, etc.
                if ent.label_ in ['PERSON', 'ORG', 'GPE', 'PRODUCT', 'EVENT', 'WORK_OF_ART', 'LAW']:
                    entities.append(ent.text.strip())

        else:
            # Fallback: Simple extraction of capitalized words/phrases
            pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:-[A-Z][a-z]+)*\b'
            matches = re.findall(pattern, query)
            entities = [m.strip() for m in matches if len(m.strip()) > 1]

        # Remove duplicates and return list of unique entities
        seen = set()
        unique_entities = []
        for ent in entities:
            ent_lower = ent.lower()
            if ent_lower not in seen:
                seen.add(ent_lower)
                unique_entities.append(ent)

        return unique_entities

    def find_entity_nodes(self, graph: nx.DiGraph, entities: List[str]) -> Dict[str, List[str]]:
        """
        Find nodes in the graph that match the query entities.

        Args:
            graph: NetworkX DiGraph
            entities: List of entity names from query
        
        Returns:
            Dictionary mapping entity names to list of matching node names in graph
            e.g. {"entity1": ["node1", "node2"], "entity2": ["node3"]}

        TODO:
        - Match entities to graph nodes (exact match, partial match, fuzzy match)
        - Handle variations
        - Return all possible matches

        """
        entity_to_nodes = {}
        all_nodes = list(graph.nodes())

        for entity in entities:
            matches = []
            entity_lower = entity.lower()

            for node in all_nodes:
                node_lower = str(node).lower()

                # Exact match
                if entity_lower == node_lower:
                    matches.append(node)
                # Substring match (entity in node or node in entity)
                elif entity_lower in node_lower or node_lower in entity_lower:
                    matches.append(node)
                # Word-level match (check if all words in entity appear in node)
                else:
                    entity_words = set(entity_lower.split())
                    node_words = set(node_lower.split())
                    # If at least 2 words match, consider it a match
                    if len(entity_words) >= 2 and len(entity_words.intersection(node_words)) >= 2:
                        matches.append(node)

            if matches:
                entity_to_nodes[entity] = matches
        
        return entity_to_nodes

    def find_paths_bfs(self, graph: nx.DiGraph, start_nodes: List[str],
                        max_hops: Optional[int] = None) -> List[Tuple[List[str], float]]:
        """
        Find all paths from start nodes using BFS traversal.

        Args: 
            graph: NetworkX DiGraph
            start_nodes: List of starting node names
            max_hops: Maximum number of hops (default: self.max_path_length)
        
        Returns:
            List of (path, path_confidence) tuples
            - path: List of node names [node1, node2, node3, ...]
            - path_confidence: Cumulative confidence score (product of edge confidences)
        """
        if max_hops is None:
            max_hops = self.max_path_length
        
        paths = []
        queue = deque()

        # Initialize queue with all start nodes
        for start_node in start_nodes:
            if start_node in graph:
                queue.append((start_node, [start_node], 1.0))
        
        while queue:
            current_node, path, path_confidence = queue.popleft()

            # Stop if path length exceeds max_hops
            if len(path) > max_hops + 1:
                continue
            
            # Explore neighbors
            for neighbor in graph.successors(current_node):
                # Avoid cycles
                if neighbor not in path:
                    # Get edge confidence (default to 0.5 if not available)
                    edge_data = graph[current_node][neighbor]
                    edge_confidence = edge_data.get('confidence', 0.5)

                    # Calculate new path confidence (product of confidences)
                    new_confidence = path_confidence * edge_confidence

                    # Create new path 
                    new_path = path + [neighbor]

                    # Add to results (paths of length >= 2)
                    if len(new_path) >= 2:
                        paths.append((new_path, new_confidence))

                    # Continue BFS if within hop limit
                    if len(new_path) <= max_hops + 1:
                        queue.append((neighbor, new_path, new_confidence))
        
        return paths

    def score_path_relevance(self, path: List[str], query: str,
                            graph: nx.DiGraph) -> float:
        """
        Score how relevant a path is to the query.

        Args: 
            path: List of node names in the path
            query: Original query string
            graph: NetworkX DiGraph
        
        Returns:
            Relevance score (0-1, higher is more relevant)
        """
        # Method 1: count query entities in path
        query_entities = self.extract_query_entities(query)
        query_entity_lower = [e.lower() for e in query_entities]

        path_text = ' '.join([str(node).lower() for node in path])
        entity_matches = sum(1 for ent in query_entity_lower if ent in path_text)
        entity_score = min(1.0, entity_matches) / max(1, len(query_entities))

        # Method 2: Semantic similarity (if embedding model is available)
        semantic_score = 0.5 # default
        if self.embedding_model:
            try:
                # Create path description
                path_triples = self.get_path_triples(graph, path)
                path_description = ' '.join([f"{s} {r} {o}" for s, r, o in path_triples])

                # Compute similarity
                query_embedding = self.embedding_model.encode(query, convert_to_tensor=True)
                path_embedding = self.embedding_model.encode(path_description, convert_to_tensor=True)
                semantic_score = util.cos_sim(query_embedding, path_embedding).item()
                # Normalize to 0-1
                semantic_score = max(0.0, semantic_score)
            except Exception as e:
                print(f"Semantic similarity calculation failed: {e}")

        # Combine scores (weighted average)
        combined_score = 0.6 * entity_score + 0.4 * semantic_score
        return combined_score

    def find_relevant_paths(self, graph: nx.DiGraph, query: str,
                            top_k: int=5) -> List[Dict]:
        """
        Main method: Find top-k most relevant reasoning paths for the query.

        Args:
            graph: NetworkX DiGraph from kg_construction
            query: Query String
            top_k: Number of top paths to return
        
        Returns:
            List of dictionaries, each containing:
            {
                'path': [node1, node2, node3, ...],
                'confidence': 0.9, # path confidence
                'relevance': 0.85, # relevance to query
                'score': 0.77, # combined score
                'triples': [(subj, rel, obj), ...] # triples along the path
             }

        """
        # Step 1: Extract entities from query
        entities = self.extract_query_entities(query)
        if not entities:
            print(f"No entities found in query: {query}")
            return []

        # Step 2: Find entity nodes in graph
        entity_to_nodes = self.find_entity_nodes(graph, entities)
        if not entity_to_nodes:
            print(f"No matching nodes found for entities: {entities}")
            return []

        # Step 3: Collect all start nodes
        start_nodes = []
        for nodes in entity_to_nodes.values():
            start_nodes.extend(nodes)
        start_nodes = list(set(start_nodes)) # Remove duplicates

        # Step 4: Find paths using BFS
        all_paths = self.find_paths_bfs(graph, start_nodes)

        if not all_paths:
            print(f"No paths found from start nodes: {start_nodes}")
            return []
        
        # Step 5: Score each path
        scored_paths = []
        for path, path_confidence in all_paths:
            relevance = self.score_path_relevance(path, query, graph)
            # Combined score: weighted average of confidence and relevance
            combined_score = 0.5 * path_confidence + 0.5 * relevance

            triples = self.get_path_triples(graph, path)

            scored_paths.append({
                'path': path,
                'confidence': path_confidence,
                'relevance': relevance,
                'score': combined_score,
                'triples': triples
            })

        # Step 6: Sort by combined score and return top-k
        scored_paths.sort(key=lambda x: x['score'], reverse=True)

        return scored_paths[:top_k]

    def get_path_triples(self, graph: nx.DiGraph, path: List[str]) -> List[Tuple[str, str, str]]:
        """
        Extract triples along a path.

        Args:
            graph: NetworkX DiGraph
            path: List of node names [node1, node2, node3, ...]

        Returns:
            List of (subject, relation, object) tuples
            e.g., [(node1, relation1, node2), (node2, relation2, node3), ...]
        """
        triples = []

        for i in range(len(path) - 1):
            source = path[i]
            target = path[i + 1]

            if graph.has_edge(source, target):
                edge_data = graph[source][target]
                relation = edge_data.get('label', 'related_to') # Default relation name
                triples.append((source, relation, target))

        return triples




