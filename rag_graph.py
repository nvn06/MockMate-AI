import logging
import vector_store

# Configure logging
logger = logging.getLogger("MockMate.rag_graph")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def store_vectors(chunks):
    """
    Encode chunks and store them in ChromaDB (forwarded from legacy in-memory store).
    Uses a default filename 'legacy_document.txt'.
    """
    logger.warning("store_vectors called from legacy rag_graph module. Forwarding to vector_store.")
    try:
        vector_store.store_chunks("legacy_document.txt", chunks)
    except Exception as e:
        logger.error(f"Legacy store_vectors failed: {e}")
        raise e


def retrieve_docs(query, n_results=20):
    """
    Return top-n_results chunks most similar to the query (forwarded from legacy in-memory store).
    
    Args:
        query (str): Search query.
        n_results (int): Top-K elements to retrieve.
        
    Returns:
        list[str]: Chunks matching the query.
    """
    logger.warning("retrieve_docs called from legacy rag_graph module. Forwarding to vector_store.")
    try:
        results = vector_store.retrieve_chunks(query, n_results=n_results)
        return [r["chunk"] for r in results]
    except Exception as e:
        logger.error(f"Legacy retrieve_docs failed: {e}")
        return []