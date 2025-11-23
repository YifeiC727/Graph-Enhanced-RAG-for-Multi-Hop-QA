import json
import config
from openai import OpenAI
from typing import List, Dict, Optional, Tuple

"""
Dual-Source Evidence Fusion
This stage fuses evidence from two sources:
1. Structured reasoning paths and supporting triples from the graph
2. Unstructured original document passages ranked by relevance
"""

class EvidenceFusion:
    def __init__(self, api_key: Optional[str] = None, fusion_strategy: Optional[str] = None):
        """ Initialize the EvidenceFusion module.

        Args:
            api_key: Optional OpenAI API key (if not provided, will use config.CAMELLIA_KEY)
            fusion_strategy: Fusion strategy to use ('concatenation', 'weighted_prompting', 'iterative_refinement')
        """
        # Use provided api_key, or fall back to config
        self.api_key = api_key or config.CAMELLIA_KEY
        if not self.api_key:
            raise ValueError("API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
       
        self.client = OpenAI(api_key=self.api_key)
        self.model = config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE
        self.fusion_strategy = fusion_strategy or config.FUSION_STRATEGY

    def normalize_answer(self, answer: str) -> str:
        """
        Normalize LLM output to match expected format for strict accuracy.
        
        Args:
            answer: Raw LLM output
            
        Returns:
            Normalized answer (yes/no, entity name, Before/After, or Insufficient information.)
        """
        if not answer:
            return "Insufficient information."
        
        answer = answer.strip()
        
        # Remove common prefixes/suffixes
        answer = answer.strip('.,!?;:')
        
        # Check for yes/no (case insensitive)
        answer_lower = answer.lower()
        if answer_lower.startswith('yes') or answer_lower == 'yes':
            return 'yes'
        elif answer_lower.startswith('no') and len(answer.split()) <= 2:  # "no" or "no."
            return 'no'
        
        # Check for Insufficient information
        if 'insufficient' in answer_lower and 'information' in answer_lower:
            return 'Insufficient information.'
        
        # Check for Before/After
        if answer.startswith('Before'):
            return 'Before'
        elif answer.startswith('After'):
            return 'After'
        
        # For entity names, extract first line or first sentence
        # Remove common phrases like "The answer is", "According to", etc.
        common_prefixes = [
            'the answer is', 'answer:', 'according to', 'based on',
            'the entity is', 'the person is', 'the company is'
        ]
        for prefix in common_prefixes:
            if answer_lower.startswith(prefix):
                answer = answer[len(prefix):].strip(' :.,')
                break
        
        # Take first line or first sentence
        answer = answer.split('\n')[0].split('.')[0].strip()
        
        return answer

    def format_structured_evidence(self, reasoning_paths: List[Dict]) -> str:
        """
        Format structured evidence (reasoning paths and triples) into text.

        Args:
            reasoning_paths: List of reasoning paths from graph_reasoning
                            Each path contains: 'path', 'triples', 'confidence', 'relevance', 'score'
        
        Returns:
            Formatted text of structured evidence
        """
        if not reasoning_paths:
            return "No structured evidence provided."
        
        formatted_evidence = '=== Structured Reasoning Paths ===\n\n'

        for i, path_info in enumerate(reasoning_paths, 1):
            # path_info is the element of the list
            path = path_info.get('path', [])
            triples = path_info.get('triples', [])
            confidence = path_info.get('confidence', 0.0)
            relevance = path_info.get('relevance', 0.0)
            
            # Format the path as a string
            formatted_evidence += f"Path {i} (Confidence: {confidence:.2f}, Relevance: {relevance:.2f}):\n"
            formatted_evidence += f"  Entities: {' -> '.join(path)}\n"
            formatted_evidence += "  Triples:\n"

            for subj, rel, obj in triples:
                formatted_evidence += f"    - {subj} --[{rel}]--> {obj}\n"

            formatted_evidence += "\n"

        return formatted_evidence

    def format_unstructured_evidence(self, retrieval_results: List[Dict], top_k: int = 5) -> str:
        """
        Format unstructured evidence (original document content) into text.

        Args:
            retrieval_results: List of retrieved documents with 'text' and 'score' keys (optionally)
            top_k: Number of top documents to include

        Returns:
            Formatted string of unstructured evidence
        """
        if not retrieval_results:
            return "No unstructured evidence provided."

        # Sort by score if avaliable, take top_k
        sorted_results = sorted(retrieval_results, 
                                key=lambda x: x.get('score', 0.0),
                                reverse=True
                            )[:top_k]

        formatted_evidence = '=== Unstructured Document Passages ===\n\n'

        for i, result in enumerate(sorted_results, 1):
            text = result.get('text', '')
            score = result.get('score', 0.0)

            # Format the evidence as a strinh
            formatted_evidence += f"Document {i} (Relevance Score: {score:.2f}):"
            formatted_evidence += f"{text}\n\n"

        return formatted_evidence

    def concatenation_fusion(self, structured_evidence: str, unstructured_evidence: str, query: str) -> str:
        """
        Strategy (a): Simple concatenation of structured and unstructured evidence.

        Args:
            structured_evidence: Formatted structure evidence
            unstructured_evidence: Formatted unstructured evidence
            query: User query

        Returns:
            Fused evidence string
        """
        fused_evidence = f"""Query: {query} 
{structured_evidence} 
{unstructured_evidence}

Instructions: 
1. Use the structured reasoning paths above as the primary source of information.
2. The unstructured documents provide additional context.
3. **Output Format Requirements**:
   - For yes/no questions: Output ONLY "yes" or "no" (lowercase)
   - For entity questions: Output ONLY the entity name
   - For temporal questions: Output ONLY "Before" or "After"
   - If insufficient information: Output ONLY "Insufficient information."
4. Do NOT include explanations or additional text. Output ONLY the answer."""
        
        return fused_evidence

    def weighted_prompting_fusion(self, structured_evidence: str, unstructured_evidence: str, query: str) -> str:
        """
        Strategy (b): Weighted prompting that instructs the LLM to prioritize structured evidence.

        Args:
            structured_evidence: Formatted structured evidence
            unstructured_evidence: Formatted unstructured evidence
            query: User query

        Returns:
            Fused evidence string with weighted instructions
        """
        fused_evidence = f"""Query: {query} 
{structured_evidence}

{unstructured_evidence}

Instructions for Answer Generation:
1. **Primary Source**: Use the structured reasoning paths and triples above as your PRIMARY source of factual information.
   - The triples represent verified relationships between entities.
   - The reasoning paths show the logical connections needed to answer the query.
   - Prioritize information from structured paths when making factual claims.

2. **Secondary Source**: Use the unstructured document passages as SUPPLEMENTARY context.
   - These provide additional details and context.
   - Use them to enrich your answer but do not contradict the structured evidence.
   - If there's a conflict, trust the structured evidence.

3. **Answer Requirements**:
   - Be precise and factual, based primarily on structured evidence.
   - **CRITICAL: Output Format Requirements**:
     * For yes/no questions: Output ONLY "yes" or "no" (lowercase, no punctuation, no explanation)
     * For entity questions: Output ONLY the entity name (e.g., "Sam Bankman-Fried", "OpenAI")
     * For temporal questions (before/after): Output ONLY "Before" or "After"
     * If information is insufficient: Output ONLY "Insufficient information."
   - Do NOT include explanations, reasoning, or additional text in your final answer.
   - The answer must be a single word or short phrase that exactly matches the expected format.

Generate your answer following these guidelines. Remember: output ONLY the answer, nothing else.
"""
        return fused_evidence

    def iterative_refinement_fusion(self, structured_evidence: str, unstructured_evidence: str,
                                   query: str) -> Tuple[str, str]:
        """
        Strategy (c): iterative refinement. First generate draft answer from structured, then enrich with unstructured.

        Args:
            structured_evidence: Formatted structured evidence
            unstructured_evidence: Formatted unstructured evidence
            query: User query
        
        Returns:
            Tuple of (draft_answer, final_answer)
        """
        # Step 1: Generate draft answer from structured evidence only
        draft_prompt = f"""Query: {query}

{structured_evidence}

Instructions: Based ONLY on the structured reasoning paths and triples above, generate a draft answer to the query.
Focus on the factual relationships shown in the triples and reasoning paths.

**Output Format Requirements**:
- For yes/no questions: Output ONLY "yes" or "no" (lowercase)
- For entity questions: Output ONLY the entity name
- For temporal questions: Output ONLY "Before" or "After"
- If insufficient information: Output ONLY "Insufficient information."
Do NOT include explanations. Output ONLY the answer.
"""
        
        try:
            draft_response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise answer generator. Output ONLY the answer (yes/no, entity name, Before/After, or Insufficient information.). Do NOT include explanations."},
                    {"role": "user", "content": draft_prompt}
                ],
                temperature=self.temperature,
                max_tokens=500
            )
            draft_answer_raw = draft_response.choices[0].message.content.strip()
            draft_answer = self.normalize_answer(draft_answer_raw)
        except Exception as e:
            print(f"Error generating draft answer: {e}")
            draft_answer = "Insufficient information."
        
        # Step 2: Refine with unstructured evidence
        refinement_prompt = f"""Query: {query}

Draft Answer (from structured evidence):
{draft_answer}

Additional Context (unstructured documents):
{unstructured_evidence}

Instructions: Refine and enrich the draft answer above using the additional unstructured context.
- Keep the core factual claims from the draft answer (based on structured evidence).
- Add relevant details, examples, or context from the unstructured documents.
- Improve clarity and completeness while maintaining accuracy.
- If the unstructured documents contradict the draft answer, note this but prioritize structured evidence.

**Output Format Requirements**:
- For yes/no questions: Output ONLY "yes" or "no" (lowercase)
- For entity questions: Output ONLY the entity name
- For temporal questions: Output ONLY "Before" or "After"
- If insufficient information: Output ONLY "Insufficient information."
Do NOT include explanations. Output ONLY the refined answer.
"""
        
        try:
            refinement_response = self.client.chat.completions.create(
                model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an answer refinement expert. Output ONLY the refined answer (yes/no, entity name, Before/After, or Insufficient information.). Do NOT include explanations."},
                        {"role": "user", "content": refinement_prompt}
                    ],
                temperature=self.temperature,
                max_tokens=800
            )
            final_answer_raw = refinement_response.choices[0].message.content.strip()
            final_answer = self.normalize_answer(final_answer_raw)
        except Exception as e:
            print(f"Error refining answer: {e}")
            final_answer = draft_answer
        
        return draft_answer, final_answer
        
    def fuse_evidence(self, reasoning_paths: List[Dict], retrieval_results: List[Dict], 
                     query: str, top_k_docs: int = 5) -> Dict:
        """
        Main method: Fuse evidence from structured and unstructured sourcces using the configured strategy.

        Args:
            reasoning_paths: List of reasoning paths from graph_reasoning
            retrieval_results: List of retrieved documents from retrieval
            query: User query
            top_k_docs: Number of top documents to use from retrieval documents
        
        Returns:
            Dictionary containing:
            {
                'strategy': 'concatenation', 'weighted_prompting', 'iterative_refinement'
                'fused_evidence': fused evidence string (for concatenation / weighted), 
                'final_answer': final answer,
                'structured_evidence': formmated structured evidence,
                'unstructured_evidence': formatted unstructured evidence
            }
        """
        # Format evidence from both resources
        structured_evidence = self.format_structured_evidence(reasoning_paths)
        unstructured_evidence = self.format_unstructured_evidence(retrieval_results, top_k_docs)

        result = {
            'strategy': self.fusion_strategy,
            'structured_evidence': structured_evidence,
            'unstructured_evidence': unstructured_evidence,
            'draft_answer': None,
            'final_answer': None,
            'fused_evidence': None
        }

        # Apply fusion strategy
        if self.fusion_strategy == 'concatenation':
            fused_evidence = self.concatenation_fusion(structured_evidence, unstructured_evidence, query)
            result['fused_evidence'] = fused_evidence

            # Generate answer from fused evidence
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a precise answer generator. Output ONLY the answer (yes/no, entity name, Before/After, or Insufficient information.). Do NOT include explanations or additional text."},
                        {"role": "user", "content": fused_evidence}
                    ],
                    temperature=self.temperature,
                    max_tokens=800
                )
                answer_raw = response.choices[0].message.content.strip()
                result['final_answer'] = self.normalize_answer(answer_raw)
            except Exception as e:
                print(f"Error generating answer: {e}")
                result['final_answer'] = "Insufficient information."
        
        elif self.fusion_strategy == 'weighted_prompting':
            fused_evidence = self.weighted_prompting_fusion(structured_evidence, unstructured_evidence, query)
            result['fused_evidence'] = fused_evidence
            
            # Generate answer with weighted instructions
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a precise answer generator that prioritizes structured evidence for factual claims."},
                        {"role": "user", "content": fused_evidence}
                    ],
                    temperature=self.temperature,
                    max_tokens=800
                )
                answer_raw = response.choices[0].message.content.strip()
                result['final_answer'] = self.normalize_answer(answer_raw)
            except Exception as e:
                print(f"Error generating answer: {e}")
                result['final_answer'] = "Insufficient information."
        
        elif self.fusion_strategy == 'iterative_refinement':
            draft_answer, final_answer = self.iterative_refinement_fusion(
                structured_evidence, unstructured_evidence, query
            )
            result['draft_answer'] = draft_answer
            result['final_answer'] = final_answer
        
        else:
            raise ValueError(f"Unknown fusion strategy: {self.fusion_strategy}."
                            f"Must be one of: concatenation, weighted_prompting, iterative_refinement")
        
        return result

    def generate_answer_only(self, reasoning_paths: List[Dict], retrieval_results: List[Dict], 
                           query: str, top_k_docs: int = 5) -> str:
        """
        Fuse evidence and return the final answer
        """
        result = self.fuse_evidence(reasoning_paths, retrieval_results, query, top_k_docs)
        return result.get('final_answer', '')

