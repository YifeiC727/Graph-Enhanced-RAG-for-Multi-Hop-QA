# Graph-Enhanced RAG System

A dual-source graph-enhanced retrieval framework for multi-hop question answering.

## Project Structure

```
graph_enhanced_rag/
├── kg_construction.py           # Stage 1: Dynamic Knowledge Graph Construction
├── graph_reasoning.py            # Stage 2: Graph-Based Reasoning
├── evidence_fusion.py            # Stage 3: Dual-Source Evidence Fusion
├── evaluation.py                # Stage 4: Evaluation
├── pipeline.py                   # Complete pipeline integration
├── config.py                     # Configuration
├── requirements.txt              # Dependencies
└── utils/
    └── retrieval.py              # Initial vector retrieval
```

## Usage

```bash
# Run complete pipeline (processes all queries from MultiHopRAG.json)
python pipeline.py

# The pipeline will:
# 1. Load queries from ../Corpus_RAG_Data/MultiHopRAG.json
# 2. Process each query through all stages
# 3. Save results to results.json
# 4. Run evaluation and save to evaluation_results.json
```

## Four-Stage Pipeline

1. **Stage 1**: Extract triples from retrieved documents, build dynamic KG
2. **Stage 2**: Apply graph reasoning to find inference paths
3. **Stage 3**: Fuse structured (graph paths) and unstructured (documents) evidence
4. **Stage 4**: Evaluate on multi-hop QA benchmarks

## Pipeline Architecture

```
pipeline.py (Main entry point, integrates all stages)
    ↓
    ├─→ utils/retrieval.py 
    │    (Vector retrieval from corpus.json, returns top-k document chunks)
    │    ↓ Output: retrieval_results
    │
    ├─→ kg_construction.py (Stage 1)
    │    ↓ Input: retrieval_results + query
    │    ↓ Internal calls:
    │    │   - LLM-based triple extraction (encapsulated in kg_construction.py)
    │    │   - Entity validation and normalization
    │    │   - Graph construction utilities
    │    ↓ Output: NetworkX graph or graph.json
    │
    ├─→ graph_reasoning.py (Stage 2)
    │    ↓ Input: graph + query
    │    ↓ Task: Graph traversal to find reasoning paths
    │    ↓ Output: reasoning_paths (list of paths)
    │
    ├─→ evidence_fusion.py (Stage 3)
    │    ↓ Input: reasoning_paths + original retrieval_results
    │    ↓ Task: Fuse structured paths + unstructured documents
    │    ↓ Output: fused_evidence
    │
    └─→ evaluation.py (Stage 4)
         ↓ Input: fused_evidence + MultiHopRAG.json (ground truth)
         ↓ Task: Evaluate accuracy, evidence quality, etc.
```

