import json
import os
from typing import List, Dict, Optional
from pathlib import Path
from tqdm import tqdm

# import modules
from utils.retrieval import VectorRetriever
from kg_construction import KnowledgeGraphBuilder
from graph_reasoning import GraphReasoner
from evidence_fusion import EvidenceFusion
from evaluation import RAGEvaluator
import config

"""
Pipeline integration for the graph-enhanced RAG system
"""

class GraphRAGPipeline:
    def __init__(self, corpus_path: str,
                 embedding_model: Optional[str] = None,
                 fusion_strategy: Optional[str] = None,
                 use_rerank: bool = False,
                 cache_dir: Optional[str] = None,
                 use_cache: bool = True):
        """
        Full pipeline

        Args:
            corpus_path: Path to corpus.json file
            embedding_model: model name (default from config.EMBEDDING_MODEL)
            fusion_strategy: 'concatenation', 'weighted_prompting', 'iterative_refinement'
            use_rerank: whether to use reranking
            cache_dir: Directory to store cache (default: './cache')
            use_cache: Whether to use cache for initialization (default: True)
        """
        self.corpus_path = corpus_path
        self.use_rerank = use_rerank
        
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

        # Step 1: Initial Vector Retrieval (with caching)
        print("Initializing retriever...")
        self.retriever = VectorRetriever(
            corpus_path=corpus_path,
            embedding_model=embedding_model,
            use_rerank=use_rerank,
            cache_dir=str(cache_dir),
            use_cache=use_cache
        )

        # Step 2: Knowledge Graph Construction
        print("Initializing KG builder...")
        self.kg_builder = KnowledgeGraphBuilder()

        # Step 3: Graph Reasoning (SentenceTransformer and spaCy are auto-cached)
        print("Initializing graph reasoner...")
        self.reasoner = GraphReasoner(
            embedding_model=embedding_model,
            cache_dir=str(cache_dir),
            use_cache=use_cache
        )

        # Step 4: Evidence Fusion
        print("Initializing evidence fusion...")
        self.fusion = EvidenceFusion(fusion_strategy=fusion_strategy)
        print("Pipeline initialized successfully!")

    def process_query(self, query: str, top_k_retrieval: Optional[int] = None,
                    top_k_paths: int = 5, top_k_docs: int = 5, verbose: bool = False) -> Dict:
        """
        Process a user query through pipeline

        Args:
            query: user query string
            top_k_retrieval: number of documents to retreive
            top_k_paths: number of reasoning paths to generate
            top_k_docs: number of documents to use in the fusion
            verbose: whether to print detailed progress
        
        Returns: 
            Dictionary containing:
            {
                'query': query,
                'retrieval_results': [...],
                'gragh': NetworkX DiGraph,
                'reasoning_paths': [...],
                'final_answer': '...',
                'fusion_result': {...}
            }
        """
        result = {
            'query': query,
            'retrieval_results': None,
            'graph': None,
            'reasoning_paths': None,
            'final_answer': None,
            'fusion_result': None
        }

        # Step 1: Initial vector retrieval
        if verbose:
            print(f"Processing query {query[:50]}...")
        retrieval_results = self.retriever.retrieve(query, top_k=top_k_retrieval)
        result['retrieval_results'] = retrieval_results

        # Step 2: KG Construction
        graph = self.kg_builder.process_retrieval_results(retrieval_results, query)
        result['graph'] = graph

        if graph.number_of_nodes() == 0:
            if verbose:
                print("Empty Graph")
            return result

        # Step 3: Graph Reasoning
        reasoning_paths = self.reasoner.find_relevant_paths(
            graph=graph,
            query=query,
            top_k=top_k_paths
        )
        result['reasoning_paths'] = reasoning_paths

        # Step 4: Evidence Fusion
        fusion_result = self.fusion.fuse_evidence(
            reasoning_paths=reasoning_paths,
            retrieval_results=retrieval_results,
            query=query,
            top_k_docs=top_k_docs
        )
        result['fusion_result'] = fusion_result
        result['final_answer'] = fusion_result.get('final_answer', '')

        return result

    def process_all_queries(self, multihop_rag_path: str,
                           output_path: Optional[str] = None,
                           top_k_retrieval: Optional[int] = None,
                           top_k_paths: int = 5,
                           top_k_docs: int = 5,
                           save_interval: int = 10,
                           resume: bool = True,
                           evaluate: bool = True,
                           evaluation_output: Optional[str] = None,
                           k_values: List[int] = [5, 10]) -> List[Dict]:
        """
        Process all queries with periodic saving and resume capability

        Args:
            multihop_rag_path: Path to MultiHopRAG.json file
            output_path: Optional path to save results
            top_k_retrieval: Number of documents to retrieve
            top_k_paths: Number of reasoning paths to find
            top_k_docs: Number of documents to use in fusion
            save_interval: Save results every N queries (default: 10)
            resume: If True, skip already processed queries (default: True)
            evaluate: Whether to run evaluation after processing (default: True)
            evaluation_output: Path to save evaluation results (default: None, prints to console)
        
        Returns:
            List of result dictionaries
        """
        print(f"\nLoading queries from {multihop_rag_path}...")
        with open(multihop_rag_path, 'r') as f:
            query_data = json.load(f)

        print(f"Found {len(query_data)} queries to process")

        # Load existing results if resuming
        processed_queries = set()
        results = []
        start_idx = 0
        
        if resume and output_path and Path(output_path).exists():
            try:
                with open(output_path, 'r') as f:
                    existing_results = json.load(f)
                    results = existing_results
                    processed_queries = {r.get('query', '') for r in existing_results if r.get('query')}
                    start_idx = len(existing_results)
                    print(f"Resuming: Found {len(existing_results)} already processed queries")
            except Exception as e:
                print(f"Warning: Could not load existing results: {e}")
                results = []

        # process each query
        for i, data in enumerate(tqdm(query_data[start_idx:], 
                                     desc="Processing queries",
                                     initial=start_idx,
                                     total=len(query_data))):
            query = data.get('query', '')
            if not query:
                continue
            
            # Skip if already processed
            if resume and query in processed_queries:
                continue

            try:
                # process query (verbose=False to reduce output)
                result = self.process_query(
                    query=query, 
                    top_k_retrieval=top_k_retrieval, 
                    top_k_paths=top_k_paths, 
                    top_k_docs=top_k_docs,
                    verbose=False
                )

                # Add groundtruth info
                result['ground_truth'] = {
                    'answer': data.get('answer', ''),
                    'question_type': data.get('question_type', ''),
                    'evidence_list': data.get('evidence_list', [])
                }

                results.append(result)
                processed_queries.add(query)

                # Periodic saving
                if output_path and (i + 1) % save_interval == 0:
                    with open(output_path, 'w') as f:
                        json.dump(results, f, indent=2, default=str)
                    tqdm.write(f"Saved progress: {len(results)}/{len(query_data)} queries processed")
            
            except Exception as e:
                print(f"\nError processing query {i+1}: {e}")
                print(f"Query {query[:100]}...")
                # Continue with next query
                continue

        # Final save
        if output_path:
            print(f"\nSaving final results to {output_path}...")
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"Results saved successfully! Total: {len(results)} queries")

        # Evaluation
        if evaluate and len(results) > 0:
            print("\nRunning evaluation...")
            evaluator = RAGEvaluator()
            evaluation_metrics = evaluator.evaluate_all(results=results, k_values=k_values)

            if evaluation_output:
                with open(evaluation_output, 'w') as f:
                    json.dump(evaluation_metrics, f, indent=2, default=str)
                print(f"Evaluation results saved to {evaluation_output}")

        return results

# main execution
if __name__ == '__main__':
    corpus_path = '../Corpus_RAG_Data/corpus.json'
    multihop_rag_path = '../Corpus_RAG_Data/MultiHopRAG.json'
    output_path = 'results.json'
    evaluation_output = 'evaluation_results.json'  # Evaluation results file

    # initialize pipeline
    pipeline = GraphRAGPipeline(
        corpus_path=corpus_path, 
        fusion_strategy='weighted_prompting', 
        use_rerank=False
    )

    # process all queries with optimizations
    results = pipeline.process_all_queries(
        multihop_rag_path=multihop_rag_path,
        output_path=output_path,
        top_k_retrieval=10,
        top_k_paths=5,
        top_k_docs=5,
        save_interval=10,  # Save every 10 queries
        resume=True,  # Resume from previous run if interrupted
        evaluate=True,  # Enable evaluation
        evaluation_output=evaluation_output,  # Save evaluation results
        k_values=[5, 10]  # K values for retrieval metrics
    )

    print(f"\nProcessing complete: {len(results)} queries processed")
    print(f"Results saved to {output_path}")
    if evaluation_output:
        print(f"Evaluation saved to {evaluation_output}")



        