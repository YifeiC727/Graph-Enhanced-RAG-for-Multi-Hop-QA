import json
import os
import re
from typing import List, Optional, Tuple
from collections import defaultdict
from tqdm import tqdm
import networkx as nx
from openai import OpenAI
import config

"""
Dynamic Knowledge Graph Construction
This stage will extract structured triples (subject, relation, object) from retrieved documents using LLM-based reasoning.
"""

class KnowledgeGraphBuilder:
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the KnowledgeGraphBuilder with Optional API key"""
        self.api_key = api_key or config.CAMELLIA_KEY
        if not self.api_key:
            raise ValueError("API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE
        self.max_triples_per_doc = config.MAX_TRIPLES_PER_DOC
        self.min_confidence_score = config.MIN_CONFIDENCE_SCORE

        # Initialize the graph
        self.graph = nx.DiGraph()

    def extract_triples(self, text: str, query: Optional[str] = None) -> List[Tuple[str, str, str, float]]:
        """ 
        Extract triples (subject, relation, object) from text using LLM

        Args: 
            text: Input text to extract triples from
            query: Optional query context for reasoning

        Returns:
            List of triples (subject, relation, object, confidence score)
        """
        # Construct prompt
        if query:
            prompt = f"""Extract knowledge triples (subject, relation, object) from the following text.
Focus on entities and relationships that are relevant to this query: "{query}"

Text:
{text}

Instructions:
1. Extract factual triples in the format: (subject, relation, object)
2. Subjects and objects should be specific entities (people, organizations, locations, concepts, etc.)
3. Relations should be clear and concise verb phrases
4. For each triple, provide a confidence score between 0 and 1 based on the likelihood of the triple you think could be true.
5. Return at most {self.max_triples_per_doc} triples
6. Return ONLY valid JSON in this format:
[
    {{"subject": "...", "relation": "...", "object": "...", "confidence": 0.9}},
    ...
]

JSON:"""
        else:
            prompt = f"""Extract knowledge triples (subject, relation, object) from the following text.
Text:
{text}

Instructions:
1. Extract factual triples in the format: (subject, relation, object)
2. Subjects and objects should be specific entities (people, organizations, locations, concepts, etc.)
3. Relations should be clear, concise verb phrases
4. For each triple, provide a confidence score (0.0-1.0) indicating how certain you are about the extraction
5. Return at most {self.max_triples_per_doc} triples
6. Return ONLY valid JSON in this format:
[
    {{"subject": "...", "relation": "...", "object": "...", "confidence": 0.9}},
    ...
]

JSON:"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a knowledge extraction expert. Extract structured triples from text and return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"} if self.model.startswith("gpt-4o") else None
            )

            content = response.choices[0].message.content.strip()

            # Try to extract JSON from response
            # Match JSON array between square brackets, where \[ indicates to match the literal bracket
            # .* matches any character, where "." is any character and "*" is any number of occurrences
            json_match = re.search(r'\[.*\]', content, re.DOTALL)

            if json_match:
                # group(0) returns the entire matched string
                json_str = json_match.group(0)
            else:
                # If response is wrapped in JSON object, try to extract
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict) and "triples" in parsed:
                        json_str = json.dumps(parsed["triples"])
                    elif isinstance(parsed, list):
                        json_str = content
                    else: 
                        json_str = content
                except:
                    json_str = content

            # Parse JSON string into list of triples
            triples_data = json.loads(json_str)

            # Convert to list of tuples and filter out invalid triples
            result = []
            for item in triples_data:
                if isinstance(item, dict) and all(k in item for k in ["subject", "relation", "object", "confidence"]):
                    subject = str(item["subject"]).strip()
                    relation = str(item["relation"]).strip()
                    object = str(item["object"]).strip()
                    confidence = float(item["confidence"])

                    # Validate confidence score range
                    confidence = max(0.0, min(1.0, confidence))

                    # Filter out empty triples
                    if subject and relation and object:
                        result.append((subject, relation, object, confidence))
            return result
    
        except json.JSONDecodeError as e:
            print(f"JSON decode error: {e}")
            if 'content' in locals():
                print(f"Response content: {content[:200]}...")
            return []
        except Exception as e:
            print(f"Error extracting triples: {e}")
            return []

    def build_graph(self, triples: List[Tuple[str, str, str, float]]) -> nx.DiGraph:
        """
        Build a NetworkX graph from extracted triples.

        Args:
            triples: List of (subject, relation, object, confidence) tuples

        Returns:
            NetworkX DiGraph with nodes (entities) and edges (relations)
        """
        graph = nx.DiGraph()
        for subject, relation, obj, confidence in triples:
            graph.add_edge(subject, obj, label=relation, confidence=confidence)
        return graph

    def save_graph(self, filepath: str) -> None:
        """Save graph to JSON file"""
        graph_data = {
            "nodes": [{"id": node, **data} for node, data in self.graph.nodes(data=True)],
            "edges": [{"source": u, "target": v, **data} for u, v, data in self.graph.edges(data=True)]
        }
        with open(filepath, 'w') as f:
            json.dump(graph_data, f, indent=2)
    
    def load_graph(self, filepath: str) -> nx.DiGraph:
        """Load graph from JSON file"""
        with open(filepath, 'r') as f:
            graph_data = json.load(f)
        graph = nx.DiGraph()
        for node_data in graph_data["nodes"]:
            node_id = node_data.pop("id")
            graph.add_node(node_id, **node_data)
        for edge_data in graph_data["edges"]:
            source = edge_data.pop("source")
            target = edge_data.pop("target")
            graph.add_edge(source, target, **edge_data)
        
        self.graph = graph
        return graph
    
    def validate_entities(self, entity: str, text: str) -> bool:
        """
        Validate entity existence in text (simple check, can be enhanced).
        
        Args:
            entity: Entity name to validate
            text: Source text
            
        Returns:
            True if entity appears in text
        """
        # Simple validation: check if entity or its variations appear in text
        text_lower = text.lower()
        entity_lower = entity.lower()
        
        # Direct match
        if entity_lower in text_lower:
            return True
        
        # Check for variations (e.g., "Sam Bankman-Fried" vs "Bankman-Fried")
        entity_words = entity_lower.split()
        if len(entity_words) > 1:
            # Check if at least 2 words appear
            matches = sum(1 for word in entity_words if word in text_lower)
            if matches >= min(2, len(entity_words)):
                return True
        
        return False
    
    def process_retrieval_results(self, retrieval_results: List[dict], query: str) -> nx.DiGraph:
        """
        Main method: Process retrieval results and build knowledge graph.
        
        Args:
            retrieval_results: List of dicts with 'text' and optionally 'score' keys
            query: Query string to guide extraction
            
        Returns:
            NetworkX DiGraph representing the knowledge graph
        """
        all_triples = []
        
        # Process each retrieved document
        for i, result in enumerate(tqdm(retrieval_results, desc="Extracting triples")):
            text = result.get('text', '')
            if not text:
                continue
            
            # Extract triples from this document
            triples = self.extract_triples(text, query=query)
            
            # Validate and filter triples
            validated_triples = []
            for triple in triples:
                subject, relation, obj, confidence = triple
                
                # Filter by confidence
                if confidence < self.min_confidence_score:
                    continue
                
                # Optional: validate entities (can be disabled for speed)
                # if not (self.validate_entities(subject, text) and self.validate_entities(obj, text)):
                #     continue
                
                validated_triples.append(triple)
            
            all_triples.extend(validated_triples)
        
        # Build graph from all triples
        graph = self.build_graph(all_triples)
        
        # Store graph in instance
        self.graph = graph
        
        return graph