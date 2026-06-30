import os
import chromadb
from embeddings import create_embeddings, model
from utils import get_logger

logger = get_logger("MockMate.vector_store")

# Set up PersistentClient pointing to ./chroma_db
DB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "chroma_db"))
logger.info(f"Initializing ChromaDB PersistentClient at: {DB_DIR}")
client = chromadb.PersistentClient(path=DB_DIR)

# Cosine similarity metric collection
collection = client.get_or_create_collection(
    name="mockmate_documents",
    metadata={"hnsw:space": "cosine"}
)

def is_hash_indexed(document_hash: str) -> bool:
    """
    Check if a document has already been indexed based on its SHA256 hash.
    
    Args:
        document_hash (str): SHA256 hash of the file.
        
    Returns:
        bool: True if duplicate found, False otherwise.
    """
    try:
        results = collection.get(where={"document_hash": document_hash}, limit=1)
        exists = results is not None and results.get("ids") is not None and len(results["ids"]) > 0
        logger.info(f"SHA256 Hash '{document_hash[:10]}...' indexed status: {exists}")
        return exists
    except Exception as e:
        logger.error(f"Error checking hash indexing status: {e}")
        return False

def is_file_indexed(file_name: str) -> bool:
    """
    Check if a file name is already registered in the collection (legacy fallback).
    """
    try:
        results = collection.get(where={"file_name": file_name}, limit=1)
        exists = results is not None and results.get("ids") is not None and len(results["ids"]) > 0
        return exists
    except Exception as e:
        logger.error(f"Error checking file indexing status: {e}")
        return False

def store_chunks_data(chunks_data: list[dict]):
    """
    Batch store chunks and their metadata dictionaries in ChromaDB.
    
    Args:
        chunks_data (list[dict]): List of dictionaries with structure {"chunk": text, "metadata": meta_dict}
    """
    if not chunks_data:
        logger.warning("Empty chunks list passed for storage.")
        return
        
    try:
        documents = [item["chunk"] for item in chunks_data]
        metadatas = [item["metadata"] for item in chunks_data]
        ids = [item["metadata"]["chunk_id"] for item in chunks_data]
        
        logger.info(f"Generating vector embeddings for batch of {len(documents)} chunks...")
        embeddings = create_embeddings(documents)
        
        # Convert numpy embeddings to float lists
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()
            
        logger.info(f"Writing {len(documents)} records to ChromaDB collection in a single transaction...")
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        logger.info("Successfully stored all chunks in database.")
    except Exception as e:
        logger.error(f"Failed to store chunks data in ChromaDB: {e}")
        raise RuntimeError(f"Database insertion failed: {e}")

def store_chunks(file_name: str, chunks: list[str]):
    """
    Legacy compat handler. Wraps list of chunks into schema objects and calls store_chunks_data.
    """
    logger.warning("store_chunks called from legacy interface. Formatting text into default metadata structures.")
    chunks_data = []
    for idx, c in enumerate(chunks):
        chunks_data.append({
            "chunk": c,
            "metadata": {
                "file_name": file_name,
                "page": 1,
                "section": "General Content",
                "chunk_id": f"{file_name}_chunk_{idx}",
                "chunk_index": idx,
                "word_count": len(c.split()),
                "topic": "General",
                "document_title": file_name.rsplit(".", 1)[0].replace("_", " ").title(),
                "document_hash": "legacy_compat_hash"
            }
        })
    store_chunks_data(chunks_data)

def query_vector_store(query: str, n_results: int = 5, where_filter: dict = None) -> list[dict]:
    """
    Query the ChromaDB collection using optional metadata where filters.
    Calculates the similarity score as 1 - cosine_distance.
    
    Args:
        query (str): Query query string.
        n_results (int): Top-K records to pull.
        where_filter (dict): Metadata key-value filters (e.g. {"file_name": "x.pdf"}).
        
    Returns:
        list[dict]: List of retrieved records.
    """
    try:
        count = collection.count()
        if count == 0:
            return []
            
        query_embedding = model.encode([query])[0].tolist()
        
        # Build query parameters
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, count)
        }
        if where_filter:
            kwargs["where"] = where_filter
            
        results = collection.query(**kwargs)
        
        retrieved = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        
        for i in range(len(ids)):
            distance = distances[i]
            similarity = 1.0 - distance
            similarity_score = max(0.0, min(1.0, similarity))
            
            meta = metadatas[i]
            retrieved.append({
                "id": ids[i],
                "chunk": documents[i],
                "score": round(similarity_score, 4),
                "file_name": meta.get("file_name", "Unknown"),
                "page": meta.get("page", 1),
                "section": meta.get("section", "General Content"),
                "chunk_index": meta.get("chunk_index", -1),
                "topic": meta.get("topic", "General"),
                "word_count": meta.get("word_count", 0),
                "document_title": meta.get("document_title", "Unknown"),
                "document_hash": meta.get("document_hash", "no_hash")
            })
            
        return retrieved
    except Exception as e:
        logger.error(f"Error querying ChromaDB: {e}")
        return []

def retrieve_chunks(query: str, n_results: int = 5) -> list[dict]:
    """Legacy compatibility mapping."""
    return query_vector_store(query, n_results=n_results)

def get_indexed_documents() -> list[dict]:
    """
    Aggregate all stored records in ChromaDB to resolve unique file structures.
    """
    try:
        results = collection.get()
        if not results or not results.get("metadatas"):
            return []
            
        docs_dict = {}
        for meta in results["metadatas"]:
            doc_hash = meta.get("document_hash")
            if not doc_hash:
                continue
                
            if doc_hash not in docs_dict:
                docs_dict[doc_hash] = {
                    "file_name": meta.get("file_name", "Unknown"),
                    "document_title": meta.get("document_title", "Unknown Title"),
                    "document_hash": doc_hash,
                    "pages": set(),
                    "words": 0,
                    "chunks": 0,
                    "topics": set(),
                    "sections": set()
                }
                
            doc = docs_dict[doc_hash]
            doc["pages"].add(meta.get("page", 1))
            doc["words"] += meta.get("word_count", 0)
            doc["chunks"] += 1
            if meta.get("topic"):
                doc["topics"].add(meta.get("topic"))
            if meta.get("section") and meta.get("section") != "General Content":
                doc["sections"].add(meta.get("section"))
                
        output = []
        for h, d in docs_dict.items():
            output.append({
                "file_name": d["file_name"],
                "document_title": d["document_title"],
                "document_hash": h,
                "total_pages": len(d["pages"]),
                "word_count": d["words"],
                "chunks_count": d["chunks"],
                "topics": sorted(list(d["topics"])),
                "sections": sorted(list(d["sections"]))
            })
            
        return output
    except Exception as e:
        logger.error(f"Failed to list indexed documents from database: {e}")
        return []

def clear_database():
    """
    Delete the existing Chroma collection and recreate it.
    """
    global collection
    try:
        logger.info("Clearing ChromaDB collection...")
        try:
            client.delete_collection("mockmate_documents")
            logger.info("Deleted collection 'mockmate_documents'")
        except Exception as del_err:
            logger.warning(f"Failed to delete collection (may not exist): {del_err}")
            
        collection = client.create_collection(
            name="mockmate_documents",
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("Recreated collection 'mockmate_documents'")
    except Exception as e:
        logger.error(f"Error clearing vector database: {e}")
        raise RuntimeError(f"Database clear failure: {e}")
