import json
import os
import hashlib
from pathlib import Path
from typing import List, Dict, Optional
from llama_index.core import (
    VectorStoreIndex,
    Document,
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.extractors import BaseExtractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker
from llama_index.core.schema import QueryBundle, MetadataMode
import config

"""
Initial vector retrieval
This module handles document retrieval using vector similarity search from corpus.
"""

class JSONReader:
    """JSON reader for loading corpus documents."""
    def load_data(self, input_file: str) -> List:
        """Load data from the input file"""
        documents = []
        with open(input_file, 'r') as file:
            load_data = json.load(file)
        for data in load_data:
            metadata = {
                "title": data.get('title', ''),
                "published_at": data.get('published_at', ''),
                "source": data.get('source', '')
            }
            doc = Document(text=data.get('body', ''), metadata=metadata)
            documents.append(doc)
        return documents

class CustomExtractor(BaseExtractor):
    """Custom metadata extractor."""

    async def aextract(self, nodes) -> List[Dict]:
        metadata_list = [
            {
                "title": node.metadata.get("title", ""),
                "source": node.metadata.get("source", ""),
                "published_at": node.metadata.get("published_at","")
            }
            for node in nodes
        ]
        return metadata_list

class VectorRetriever:
    """Vector-based document retriever."""
    def __init__(self,
               corpus_path: str,
               embedding_model: Optional[str] = None,
               chunk_size: int = 256,
               chunk_overlap: float = 0.1,
               use_rerank: bool = False,
               cache_dir: Optional[str] = None,
               use_cache: bool = True):
        """
        Initialize the Vectorretriever.

        Args:
            corpus_path: Path to corpus.json file
            embedding_model: Embedding model name (default from config EMBEDDING_MODEL)
            chunk_size: Size of text chunks (default: 256)
            chunk_overlap: Overlap ratio between chunks (default: 0.1)
            use_rerank: Whether to use reranking (default: False)
            cache_dir: Directory to store cache (default: './cache')
            use_cache: Whether to use cache (default: True)
        """
        self.corpus_path = corpus_path
        self.embedding_model_name = embedding_model or config.EMBEDDING_MODEL
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_rerank = use_rerank
        self.use_cache = use_cache
        
        # Set up cache directory
        if cache_dir is None:
            # Try to get from __file__ (when running as script)
            try:
                cache_dir = Path(__file__).parent.parent / 'cache'
            except NameError:
                # When running in Jupyter, use current working directory
                cache_dir = Path.cwd() / 'cache'
        else:
            cache_dir = Path(cache_dir)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Initialize embedding model
        # OpenAIEmbedding will automatically use OPENAI_API_KEY from environment
        self.embed_model = OpenAIEmbedding(
            model=self.embedding_model_name,
            embed_batch_size=10,
            api_key=config.CAMELLIA_KEY  # Explicitly pass API key from config
        )
        
        # Set global embedding model
        Settings.embed_model = self.embed_model

        # Initialize text splitter
        # Calculate chunk_overlap as integer (number of characters)
        chunk_overlap_int = int(self.chunk_size * self.chunk_overlap)
        self.text_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=chunk_overlap_int
        )

        # Initialize reranker if needed
        self.reranker = None
        if self.use_rerank:
            try:
                self.reranker = FlagEmbeddingReranker(
                    model='BAAI/bge-reranker-large',
                    top_n=config.TOP_K_AFTER_RERANK
                )
            except Exception as e:
                print(f"Warning: Could not initialize reranker: {e}")
                self.use_rerank = False

        # Build or load index
        self.index = None
        self._build_or_load_index()

    def _get_cache_key(self) -> str:
        """Generate cache key based on configuration."""
        # Create a hash from relevant parameters
        key_string = f"{self.corpus_path}_{self.embedding_model_name}_{self.chunk_size}_{self.chunk_overlap}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cache_path(self) -> Path:
        """Get cache directory path for this index."""
        cache_key = self._get_cache_key()
        return self.cache_dir / f"vector_index_{cache_key}"
    
    def _build_or_load_index(self):
        """Build vector index from corpus or load from cache."""
        cache_path = self._get_cache_path()
        
        # Try to load from cache
        if self.use_cache and cache_path.exists():
            try:
                print(f"Loading vector index from cache: {cache_path}")
                storage_context = StorageContext.from_defaults(persist_dir=str(cache_path))
                self.index = load_index_from_storage(storage_context, embed_model=self.embed_model)
                print("Index loaded successfully from cache!")
                return
            except Exception as e:
                print(f"Warning: Could not load index from cache: {e}")
                print("Rebuilding index...")
        
        # Build new index
        print("Loading corpus...")
        reader = JSONReader()
        documents = reader.load_data(self.corpus_path)

        print("Processing documents...")
        transformations = [self.text_splitter]
        pipeline = IngestionPipeline(transformations=transformations)
        nodes = pipeline.run(documents=documents)

        print("Building vector index...")
        self.index = VectorStoreIndex(nodes, show_progress=True)
        print("Index built successfully!")
        
        # Save to cache
        if self.use_cache:
            try:
                print(f"Saving index to cache: {cache_path}")
                self.index.storage_context.persist(persist_dir=str(cache_path))
                print("Index cached successfully!")
            except Exception as e:
                print(f"Warning: Could not save index to cache: {e}")
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve relevant docuemnts for a query

        Args:
            query: User query string
            top_k: number of documents to retrieve (default: TOP_K_INITIAL_RETRIEVAL)
        
        Returns:
            List of dictionaries with 'text' and 'score' keys
        """
        if top_k is None:
            top_k = config.TOP_K_INITIAL_RETRIEVAL
        
        # Retrieve from index
        retriever = self.index.as_retriever(similarity_top_k=top_k * 2 if self.use_rerank else top_k)
        nodes_score = retriever.retrieve(query)
        
        # Rerank if enabled
        if self.use_rerank and self.reranker:
            query_bundle = QueryBundle(query_str=query)
            nodes_score = self.reranker.postprocess_nodes(
                nodes_score,
                query_bundle=query_bundle
            )
            # Take top_k after reranking
            nodes_score = nodes_score[:top_k]

        # Format results
        retrieval_results = []
        for ns in nodes_score:
            # Get score if available
            score = 0.0
            if hasattr(ns, 'score') and ns.score is not None:
                score = float(ns.score)
            elif hasattr(ns, 'get_score'):
                try:
                    score = float(ns.get_score())
                except:
                    score = 0.0
            
            result = {
                'text': ns.get_content(metadata_mode=MetadataMode.LLM),
                'score': score
            }
            # Add metadata if available
            if hasattr(ns, 'metadata') and ns.metadata:
                result['metadata'] = ns.metadata
            
            retrieval_results.append(result)
        
        return retrieval_results

def vector_retrieval(corpus_path: str,
                     query: str,
                     top_k: Optional[int] = None,
                     embedding_model: Optional[str] = None,
                     use_rerank: bool = False) -> List[Dict]:
    """
    Convenience function for vector retrieval.

    Args:
        corpus_path: Path to corpus.json file
        query: Use query string
        top_k: number of documents to retrieve (default: TOP_K_INITIAL_RETRIEVAL)
        embedding_model: Embedding model name
        use_rerank: Whether to use reranking

    Returns:
        List of dictionaries with 'text' and 'score' keys
    """
    retriever = VectorRetriever(
        corpus_path=corpus_path,
        embedding_model=embedding_model,
        use_rerank=use_rerank
    )
    return retriever.retrieve(query, top_k=top_k)

# Example usage
if __name__ == '__main__':
    corpus_path = '../Corpus_RAG_Data/corpus.json'
    query = "Who founded FTX?"

    results = vector_retrieval(corpus_path=corpus_path, query=query, top_k=10, use_rerank=False)

    print(f"Retrieved {len(results)} documents:")
    for i, result in enumerate(results, 1):
        print(f"\nDocument {i} (Score: {result['score']:.4f}):")
        print(result['text'][:200] + '...')
