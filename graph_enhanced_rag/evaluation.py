"""
Evaluation module for RAG
Implements retrieval and response evaluation
"""
from typing import List, Dict, Optional
from collections import defaultdict
import json

class RAGEvaluator:
    """Evaluator for RAG system"""
    def __init__(self):
        """Initialize the evaluator"""
        pass

    def normalize_answer(self, answer: str) -> str:
        """
        Normalize answer for comparison

        Args:
            answer: Answer string to normalize
        
        Returns:
            Normalized answer
        """
        if not answer:
            return "Insufficient information."
        
        answer = answer.strip().strip('.,!?;:')
        answer_lower = answer.lower()

        if answer_lower.startswith('yes') or answer_lower == 'yes':
            return 'yes'
        elif answer_lower.startswith('no') and len(answer.split()) <= 2:
            return 'no'

        # Insufficient information
        if 'insufficient' in answer_lower and 'information' in answer_lower:
            return 'Insufficient information.'

        # Before/After
        if answer.startswith('Before'):
            return 'Before'
        elif answer.startswith('After'):
            return 'After'

        # Entity names - remove common prefixes
        common_prefixes = [
            'the answer is', 'answer:', 'according to', 'based on',
            'the entity is', 'the person is', 'the company is'
        ]
        for prefix in common_prefixes:
            if answer_lower.startswith(prefix):
                answer = answer[len(prefix):].strip(' :.,')
                break
        
        answer = answer.split('\n')[0].split('.')[0].strip()
        
        return answer

    def calculate_accuracy(self, predictions: List[Dict], ground_truths: List[Dict]) -> Dict:
        """
        Calculate strict accuracy (exact match)
        
        Args:
            predictions: List of {'query': str, 'answer': str}
            ground_truths: List of {'query': str, 'answer': str}
            
        Returns:
            Dictionary with accuracy metrics
        """

        if len(predictions) != len(ground_truths):
            raise ValueError("Predictions and ground truths must have same length")
        
        correct = 0
        total = len(predictions)
        details = []
        
        for pred, gt in zip(predictions, ground_truths):
            pred_norm = self.normalize_answer(pred.get('answer', ''))
            gt_norm = self.normalize_answer(gt.get('answer', ''))
            
            is_correct = (pred_norm == gt_norm)
            if is_correct:
                correct += 1
            
            details.append({
                'query': pred.get('query', ''),
                'predicted': pred.get('answer', ''),
                'predicted_normalized': pred_norm,
                'ground_truth': gt.get('answer', ''),
                'ground_truth_normalized': gt_norm,
                'correct': is_correct
            })
        accuracy = correct / total if total > 0 else 0.0

        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'details': details
        }
    
    def calculate_map_at_k(self, retrieval_results: List[Dict], 
                           ground_truth_evidence: List[List[Dict]], 
                           k: int = 10) -> float:
        """
        Calculate Mean Average Precision at K (MAP@K)
        
        Args:
            retrieval_results: List of retrieval results for each query
                Each element is a list of {'text': str, 'score': float, 'metadata': dict}
            ground_truth_evidence: List of ground truth evidence lists
                Each element is a list of evidence dicts with 'title', 'source', etc.
            k: Top K documents to consider
            
        Returns:
            MAP@K score
        """
        if len(retrieval_results) != len(ground_truth_evidence):
            raise ValueError("Retrieval results and ground truth must have same length")
        
        total_map = 0.0
        valid_queries = 0
        
        for ret_results, gt_evidences in zip(retrieval_results, ground_truth_evidence):
            if not gt_evidences:
                continue
            
            # Extract ground truth titles/sources for matching
            gt_titles = {ev.get('title', '').lower() for ev in gt_evidences}
            gt_sources = {ev.get('source', '').lower() for ev in gt_evidences}
            
            # Get top K retrieved documents
            top_k = ret_results[:k] if len(ret_results) > k else ret_results
            
            # Calculate precision at each relevant document position
            relevant_count = 0
            precision_sum = 0.0
            
            for i, doc in enumerate(top_k, 1):
                # Check if this document matches ground truth
                doc_title = doc.get('metadata', {}).get('title', '').lower() if doc.get('metadata') else ''
                doc_source = doc.get('metadata', {}).get('source', '').lower() if doc.get('metadata') else ''
                
                is_relevant = (doc_title in gt_titles) or (doc_source in gt_sources)

                if is_relevant:
                    relevant_count += 1
                    precision_at_i = relevant_count / i
                    precision_sum += precision_at_i

            # Average Precision for this query
            # MAP: average of precision@i for each relevant document found
            if relevant_count > 0:
                # Standard MAP: divide by number of relevant documents found
                # Alternative: divide by total GT evidences (penalizes missing relevant docs)
                avg_precision = precision_sum / relevant_count
                total_map += avg_precision
                valid_queries += 1

        map_at_k = total_map / valid_queries if valid_queries > 0 else 0.0
        return map_at_k

    def calculate_mrr_at_k(self, retrieval_results: List[Dict],
                           ground_truth_evidence: List[List[Dict]],
                           k: int = 10) -> float:
        """
        Calculate Mean Reciprocal Rank at K (MRR@K)
        
        Args:
            retrieval_results: List of retrieval results for each query
            ground_truth_evidence: List of ground truth evidence lists
            k: Top K documents to consider
            
        Returns:
            MRR@K score
        """
        if len(retrieval_results) != len(ground_truth_evidence):
            raise ValueError("Retrieval results and ground truth must have same length")
        
        total_rr = 0.0
        valid_queries = 0
        
        for ret_results, gt_evidences in zip(retrieval_results, ground_truth_evidence):
            if not gt_evidences:
                continue
            
            # Extract ground truth titles/sources
            gt_titles = {ev.get('title', '').lower() for ev in gt_evidences}
            gt_sources = {ev.get('source', '').lower() for ev in gt_evidences}
            
            # Get top K
            top_k = ret_results[:k] if len(ret_results) > k else ret_results
            
            # Find first relevant document
            first_relevant_rank = None
            for i, doc in enumerate(top_k, 1):
                doc_title = doc.get('metadata', {}).get('title', '').lower() if doc.get('metadata') else ''
                doc_source = doc.get('metadata', {}).get('source', '').lower() if doc.get('metadata') else ''
                
                if (doc_title in gt_titles) or (doc_source in gt_sources):
                    first_relevant_rank = i
                    break

            # Reciprocal Rank
            if first_relevant_rank:
                rr = 1.0 / first_relevant_rank
                total_rr += rr
                valid_queries += 1

        mrr_at_k = total_rr / valid_queries if valid_queries > 0 else 0.0
        return mrr_at_k

    def calculate_hit_at_k(self, retrieval_results: List[Dict],
                          ground_truth_evidence: List[List[Dict]],
                          k: int = 10) -> float:
        """
        Calculate Hit Rate at K (Hit@K)
        
        Args:
            retrieval_results: List of retrieval results for each query
            ground_truth_evidence: List of ground truth evidence lists
            k: Top K documents to consider
            
        Returns:
            Hit@K score (percentage of queries with at least one relevant doc in top K)
        """
        if len(retrieval_results) != len(ground_truth_evidence):
            raise ValueError("Retrieval results and ground truth must have same length")
        
        hits = 0
        total = 0
        
        for ret_results, gt_evidences in zip(retrieval_results, ground_truth_evidence):
            if not gt_evidences:
                continue
            
            total += 1

            # Extract ground truth
            gt_titles = {ev.get('title', '').lower() for ev in gt_evidences}
            gt_sources = {ev.get('source', '').lower() for ev in gt_evidences}
            
            # Check top K
            top_k = ret_results[:k] if len(ret_results) > k else ret_results
            
            found = False
            for doc in top_k:
                doc_title = doc.get('metadata', {}).get('title', '').lower() if doc.get('metadata') else ''
                doc_source = doc.get('metadata', {}).get('source', '').lower() if doc.get('metadata') else ''
                
                if (doc_title in gt_titles) or (doc_source in gt_sources):
                    found = True
                    break
            
            if found:
                hits += 1
        
        hit_at_k = hits / total if total > 0 else 0.0
        return hit_at_k
    
    def evaluate_retrieval(self, results: List[Dict], k_values: List[int] = [5, 10]) -> Dict:
        """
        Evaluate retrieval performance
        
        Args:
            results: List of result dicts from pipeline.process_all_queries
                Each should have 'retrieval_results' and 'ground_truth' with 'evidence_list'
            k_values: List of K values to evaluate (e.g., [5, 10])
            
        Returns:
            Dictionary with retrieval metrics
        """
        retrieval_results = []
        ground_truth_evidence = []
        
        for result in results:
            retrieval_results.append(result.get('retrieval_results', []))
            gt = result.get('ground_truth', {})
            ground_truth_evidence.append(gt.get('evidence_list', []))
        
        metrics = {}

        for k in k_values:
            map_score = self.calculate_map_at_k(retrieval_results, ground_truth_evidence, k)
            mrr_score = self.calculate_mrr_at_k(retrieval_results, ground_truth_evidence, k)
            hit_score = self.calculate_hit_at_k(retrieval_results, ground_truth_evidence, k)
            
            metrics[f'MAP@{k}'] = map_score
            metrics[f'MRR@{k}'] = mrr_score
            metrics[f'Hit@{k}'] = hit_score
        
        return metrics
    
    def evaluate_response(self, results: List[Dict]) -> Dict:
        """
        Evaluate response/answer quality
        
        Args:
            results: List of result dicts from pipeline.process_all_queries
                Each should have 'final_answer' and 'ground_truth' with 'answer'
            
        Returns:
            Dictionary with response metrics
        """
        predictions = [
            {'query': r.get('query', ''), 'answer': r.get('final_answer', '')}
            for r in results
        ]
        
        ground_truths = [
            {'query': r.get('query', ''), 'answer': r.get('ground_truth', {}).get('answer', '')}
            for r in results
        ]
        
        accuracy_metrics = self.calculate_accuracy(predictions, ground_truths)
        
        return {
            'accuracy': accuracy_metrics['accuracy'],
            'correct': accuracy_metrics['correct'],
            'total': accuracy_metrics['total'],
            'details': accuracy_metrics['details']
        }

    def evaluate_all(self, results: List[Dict], k_values: List[int] = [5, 10]) -> Dict:
        """
        Comprehensive evaluation: both retrieval and response
        
        Args:
            results: List of result dicts from pipeline.process_all_queries
            k_values: List of K values for retrieval metrics
            
        Returns:
            Dictionary with all metrics
        """
        retrieval_metrics = self.evaluate_retrieval(results, k_values)
        response_metrics = self.evaluate_response(results)
        
        all_metrics = {
            'retrieval': retrieval_metrics,
            'response': {
                'accuracy': response_metrics['accuracy'],
                'correct': response_metrics['correct'],
                'total': response_metrics['total']
            }
        }

        print("\nEvaluation Results")
        for metric_name, score in retrieval_metrics.items():
            print(f"  {metric_name} {score:.4f}")
        print(f"  Accuracy {response_metrics['accuracy']:.4f} ({response_metrics['correct']}/{response_metrics['total']})")
        
        return all_metrics
            