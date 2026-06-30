import logging
from sentence_transformers import SentenceTransformer

# Configure logging
logger = logging.getLogger("MockMate.embeddings")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

logger.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
model = SentenceTransformer("all-MiniLM-L6-v2")
logger.info("Model loaded successfully.")


def create_chunks(text, chunk_size=500, overlap=50):
    """
    Split the input text into word-based chunks.
    
    Args:
        text (str): The raw text extracted from documents.
        chunk_size (int): Number of words per chunk (default 500).
        overlap (int): Number of overlapping words between consecutive chunks (default 50).
        
    Returns:
        list[str]: Chunks of text.
    """
    if not text or not text.strip():
        logger.warning("Empty text provided. No chunks created.")
        return []

    words = text.split()
    chunks = []
    start = 0

    logger.info(f"Splitting text of {len(words)} words into chunks of size {chunk_size} with overlap {overlap}")
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        if chunk.strip():
            chunks.append(chunk)
        # Shift start forward by chunk_size minus overlap, ensuring we move at least 1 word
        start += max(1, chunk_size - overlap)

    logger.info(f"Successfully generated {len(chunks)} word chunks.")
    return chunks


def create_embeddings(chunks):
    """
    Generate vector embeddings for a list of text chunks.
    
    Args:
        chunks (list[str]): Text chunks to embed.
        
    Returns:
        numpy.ndarray: Encoded vector embeddings.
    """
    if not chunks:
        return []
    try:
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        embeddings = model.encode(chunks, show_progress_bar=False)
        logger.info("Embedding generation completed successfully.")
        return embeddings
    except Exception as e:
        logger.error(f"Failed to generate embeddings: {e}")
        raise RuntimeError(f"Embedding failure: {e}")