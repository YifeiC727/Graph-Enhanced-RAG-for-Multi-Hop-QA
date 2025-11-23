"""
Configuration file for Gragh-Enhanced RAG System
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Get project root directory
# Works both in script and Jupyter notebook
def get_project_root():
    """Get the project root directory."""
    # Try to get from __file__ (when running as script)
    try:
        return Path(__file__).parent.parent
    except NameError:
        # When running in Jupyter, use current working directory
        # Assumes notebook is in project root or graph_enhanced_rag directory
        cwd = Path.cwd()
        if (cwd / 'graph_enhanced_rag').exists():
            return cwd
        elif cwd.name == 'graph_enhanced_rag':
            return cwd.parent
        else:
            return cwd

PROJECT_ROOT = get_project_root()

# Load .env file if it exists
# Look for .env in multiple locations
env_paths = [
    PROJECT_ROOT / 'graph_enhanced_rag' / '.env',
    PROJECT_ROOT / '.env',
    Path.cwd() / '.env',  # Current working directory
]

env_loaded = False
for env_path in env_paths:
    if env_path.exists():
        load_dotenv(env_path)
        env_loaded = True
        break

if not env_loaded:
    # Try to load from current directory (fallback)
    load_dotenv()

# LLM Configuration
CAMELLIA_KEY = os.getenv("CAMELLIA_KEY")
LLM_MODEL = 'gpt-4o-mini'
LLM_TEMPERATURE = 0.0 # More deterministic for extraction

# Embedding Configuration
EMBEDDING_MODEL = 'text-embedding-ada-002'

# Graph Construction
MAX_TRIPLES_PER_DOC = 20 # Limit triples extracted per document
MIN_CONFIDENCE_SCORE = 0.7 # Minimum confidence for triple acceptance
MAX_PATH_LENGTH = 3 # Maximum hops in graph traversal

# Retrieval
TOP_K_INITIAL_RETRIEVAL = 10 # Initial vector retrieval results
TOP_K_AFTER_RERANK = 5 # After reranking

# Fusion Strategies
FUSION_STRATEGY = 'weighted_prompting' # Options: 'concatenation', 'weighted_prompting', 'iterative_refinement'

# Evaluation
EVALUATION_METRICS = ["accuracy", "evidence_coverage", "reasoning_path_quality"]