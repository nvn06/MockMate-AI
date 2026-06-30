import logging
from sentence_transformers import CrossEncoder
from vector_store import query_vector_store
from utils import get_logger

logger = get_logger("MockMate.retrieval")

# Lazy-loaded Cross-Encoder model
_re_ranker_model = None
_re_ranker_loaded = False

def get_re_ranker():
    """
    Lazy initialize the Cross-Encoder re-ranker.
    If it fails to download/load (e.g. offline or timeout), fallback gracefully.
    """
    global _re_ranker_model, _re_ranker_loaded
    if _re_ranker_loaded:
        return _re_ranker_model
        
    try:
        logger.info("Initializing Cross-Encoder model 'cross-encoder/ms-marco-MiniLM-L-6-v2'...")
        # Load lightweight Cross-Encoder
        _re_ranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
        _re_ranker_loaded = True
        logger.info("Cross-Encoder loaded successfully.")
    except Exception as e:
        logger.warning(f"Could not load Cross-Encoder: {e}. Fallback to lexical keyword overlap scoring will be used.")
        _re_ranker_model = None
        _re_ranker_loaded = True # mark as loaded (None) so we don't keep retrying
        
    return _re_ranker_model

def calculate_keyword_overlap(query: str, text: str) -> float:
    """
    Compute basic keyword overlap ratio.
    """
    q_words = set(re_clean(query).lower().split())
    t_words = set(re_clean(text).lower().split())
    if not q_words:
        return 0.0
    return len(q_words.intersection(t_words)) / len(q_words)

def re_clean(text: str) -> str:
    """Strip punctuation for clean token matching."""
    import string
    return text.translate(str.maketrans('', '', string.punctuation))

def retrieve_and_rerank(query: str, n_results: int = 5, where_filter: dict = None, active_doc_name: str = None, detected_topic: str = None) -> list[dict]:
    """
    Perform hybrid vector search -> Neural Re-ranking -> Topic/Section boost.
    
    Args:
        query (str): The search query.
        n_results (int): Final count of Top-K results to return.
        where_filter (dict): Metadata key-value filters to pass to ChromaDB.
        active_doc_name (str): The name of the active/currently uploaded document.
        detected_topic (str): The primary topic of the current context.
        
    Returns:
        list[dict]: Sorted, re-ranked list of chunks with matching scores and ranks.
    """
    # 1. Fetch more candidates from ChromaDB to re-rank (e.g., fetch 15 chunks)
    candidates_count = max(15, n_results * 3)
    candidates = query_vector_store(query, n_results=candidates_count, where_filter=where_filter)
    
    if not candidates:
        print("\n========= 🔍 RAG RETRIEVAL DEBUGGING INFO =========")
        if active_doc_name:
            print(f"Uploaded File Name: {active_doc_name}")
        if detected_topic:
            print(f"Detected Topic: {detected_topic}")
        print(f"Query: '{query}'")
        print("NO MATCHING CANDIDATES FOUND IN CHROMADB.")
        print("==================================================\n")
        return []
        
    # Try to load the neural re-ranker
    re_ranker = get_re_ranker()
    
    scored_candidates = []
    
    # 2. Neural Re-ranking predictions
    if re_ranker is not None:
        try:
            pairs = [(query, c["chunk"]) for c in candidates]
            # Predict similarity raw scores
            ce_scores = re_ranker.predict(pairs)
            
            # Map predictions
            for idx, c in enumerate(candidates):
                ce_score = ce_scores[idx]
                # Convert raw logit scores to pseudo-probability (sigmoid approximation)
                # ms-marco logit scores typically range from -10 to +10
                norm_ce = 1.0 / (1.0 + (2.71828 ** (-ce_score)))
                c["ce_score"] = round(norm_ce, 4)
        except Exception as e:
            logger.error(f"Neural re-ranking failed during prediction: {e}. Fallback to lexical.")
            re_ranker = None
            
    # 3. Blend scoring parameters (Semantic Similarity + Keyword overlap + Topic Match + Page relevance)
    for c in candidates:
        semantic_score = c["score"] # Cosine similarity score [0.0, 1.0]
        overlap_score = calculate_keyword_overlap(query, c["chunk"])
        
        # Topic boost: add boost if the chunk topic matches terms in the query
        topic_match_boost = 0.0
        if c["topic"] and c["topic"].lower() in query.lower():
            topic_match_boost = 0.08
            
        # Section boost: heading matching
        section_match_boost = 0.0
        if c["section"] and c["section"].lower() in query.lower():
            section_match_boost = 0.05
            
        if re_ranker is not None and "ce_score" in c:
            ce_score = c["ce_score"]
            # 50% Cross-Encoder, 35% Vector Semantic, 15% Keyword Overlap + Boosts
            blended = (0.50 * ce_score) + (0.35 * semantic_score) + (0.15 * overlap_score) + topic_match_boost + section_match_boost
        else:
            # Fallback blending: 70% Vector Semantic, 30% Keyword Overlap + Boosts
            blended = (0.70 * semantic_score) + (0.30 * overlap_score) + topic_match_boost + section_match_boost
            
        c["blended_score"] = round(min(1.0, blended), 4)
        scored_candidates.append(c)
        
    # 4. Sort descending by blended score
    scored_candidates.sort(key=lambda x: x["blended_score"], reverse=True)
    
    # 5. Crop to requested count and assign Rank index
    final_ranked = scored_candidates[:n_results]
    for idx, c in enumerate(final_ranked):
        c["rank"] = idx + 1
        
    # 7. Print debugging information to stdout / log stream
    print("\n========= 🔍 RAG RETRIEVAL DEBUGGING INFO =========")
    if active_doc_name:
        print(f"Uploaded File Name: {active_doc_name}")
    if detected_topic:
        print(f"Detected Topic: {detected_topic}")
    print(f"Query: '{query}'")
    print(f"Where Filter: {where_filter}")
    print(f"Number of Candidates Retrieved: {len(candidates)}")
    print("--------------------------------------------------")
    for idx, c in enumerate(final_ranked):
        print(f"Match #{idx+1}:")
        print(f"  - File Name: {c.get('file_name')}")
        print(f"  - Page Number: {c.get('page')}")
        print(f"  - Similarity Score: {c.get('score')} (Blended: {c.get('blended_score')})")
        print(f"  - Topic: {c.get('topic')} | Section: {c.get('section')}")
        print(f"  - Text Chunk: {repr(c.get('chunk')[:150])}...")
    print("==================================================\n")
        
    logger.info(f"Re-ranked {len(candidates)} candidates down to {len(final_ranked)} final chunks for query '{query}'")
    return final_ranked
