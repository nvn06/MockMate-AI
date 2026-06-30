import re
from utils import get_logger
from topic_detector import find_active_section, rule_based_topics

logger = get_logger("MockMate.chunking")

def is_heading_line(line: str) -> bool:
    """
    Determine if a line represents a heading or section break.
    """
    trimmed = line.strip()
    if not trimmed:
        return False
        
    # Markdown headings
    if trimmed.startswith(("#", "##", "###", "####")):
        return True
        
    # Standard chapter/section indicators: "Chapter 1", "Section 2.1", "1. Introduction"
    if re.match(r'^(chapter\s+\d+|section\s+\d+|ch\s+\d+|\d+\.\d+|\d+\.\s+[A-Z])', trimmed, re.IGNORECASE):
        return True
        
    # Short line in all capitals
    if len(trimmed.split()) <= 10 and trimmed.isupper() and any(c.isalpha() for c in trimmed):
        return True
        
    return False

def count_words(text: str) -> int:
    """Helper to count words in a string."""
    return len(text.split())

def split_into_sentences(text: str) -> list[str]:
    """Simple regex sentence splitter."""
    sentence_end = re.compile(r'(?<!\b\w\.\w.)(?<!\b[A-Z][a-z]\.)(?<=\.|\?)\s')
    sentences = sentence_end.split(text)
    return [s.strip() for s in sentences if s.strip()]

def build_chunk(words_list: list[str]) -> str:
    """Reconstruct text from a list of words."""
    return " ".join(words_list)

def create_semantic_chunks(pages: list[dict], global_profile: dict) -> list[dict]:
    """
    Analyze document pages and split into semantic chunks.
    
    Target size: 400-600 words.
    Overlap: 50-75 words.
    Splits when new headings/chapters appear.
    
    Args:
        pages (list[dict]): Cleaned pages from pdf_processor.
        global_profile (dict): Document outline dictionary from topic_detector.
        
    Returns:
        list[dict]: List of chunks with content and detailed metadata.
    """
    chunks = []
    chapters = global_profile.get("chapters", ["General Content"])
    doc_title = global_profile.get("document_title", "Unknown Document")
    doc_hash = pages[0].get("document_hash", "no_hash") if pages else "no_hash"
    
    current_section = "General Content"
    accumulator_words = []
    
    # Track which page number a chunk belongs to (we use the page where it starts)
    chunk_start_page = 1
    
    chunk_index = 0
    
    for page in pages:
        page_num = page["page"]
        text_content = page["text"]
        
        # Split page into lines to scan for headings, lists, or paragraph structures
        lines = text_content.splitlines()
        paragraphs = []
        current_para = []
        
        for line in lines:
            if not line.strip():
                if current_para:
                    paragraphs.append(("\n".join(current_para), False))
                    current_para = []
                continue
                
            if is_heading_line(line):
                # Flush paragraph
                if current_para:
                    paragraphs.append(("\n".join(current_para), False))
                    current_para = []
                # Add heading as a standalone paragraph marked as heading
                paragraphs.append((line, True))
            else:
                current_para.append(line)
                
        if current_para:
            paragraphs.append(("\n".join(current_para), False))
            
        for para_text, is_heading in paragraphs:
            para_words = para_text.split()
            if not para_words:
                continue
                
            # If it is a heading, we update the section name and flush the accumulator
            if is_heading:
                if accumulator_words:
                    # Flush!
                    chunk_text = build_chunk(accumulator_words)
                    word_count = len(accumulator_words)
                    
                    # Detect specific topics in this chunk text
                    chunk_topics = rule_based_topics(chunk_text)
                    primary_topic = chunk_topics[0] if chunk_topics else (global_profile["topics"][0] if global_profile.get("topics") else "General")
                    
                    chunks.append({
                        "chunk": chunk_text,
                        "metadata": {
                            "file_name": page["file_name"],
                            "page": chunk_start_page,
                            "section": current_section,
                            "chunk_id": f"{page['file_name']}_chunk_{chunk_index}",
                            "chunk_index": chunk_index,
                            "word_count": word_count,
                            "topic": primary_topic,
                            "document_title": doc_title,
                            "document_hash": doc_hash
                        }
                    })
                    chunk_index += 1
                    accumulator_words = []
                
                current_section = para_text.strip()
                chunk_start_page = page_num
                # Add heading as start of new chunk
                accumulator_words.extend(para_words)
                continue
                
            # Paragraph is not a heading. Let's decide whether to accumulate or split.
            # If the paragraph is exceptionally large (> 600 words), split by sentences
            if len(para_words) > 600:
                sentences = split_into_sentences(para_text)
                for sentence in sentences:
                    sentence_words = sentence.split()
                    if len(accumulator_words) + len(sentence_words) > 600:
                        # Flush current accumulator
                        if accumulator_words:
                            chunk_text = build_chunk(accumulator_words)
                            chunk_topics = rule_based_topics(chunk_text)
                            primary_topic = chunk_topics[0] if chunk_topics else (global_profile["topics"][0] if global_profile.get("topics") else "General")
                            
                            chunks.append({
                                "chunk": chunk_text,
                                "metadata": {
                                    "file_name": page["file_name"],
                                    "page": chunk_start_page,
                                    "section": current_section,
                                    "chunk_id": f"{page['file_name']}_chunk_{chunk_index}",
                                    "chunk_index": chunk_index,
                                    "word_count": len(accumulator_words),
                                    "topic": primary_topic,
                                    "document_title": doc_title,
                                    "document_hash": doc_hash
                                }
                            })
                            chunk_index += 1
                            # Maintain overlap of 50-75 words
                            overlap_size = min(75, max(50, len(accumulator_words) // 8))
                            accumulator_words = accumulator_words[-overlap_size:]
                        
                        chunk_start_page = page_num
                    
                    accumulator_words.extend(sentence_words)
            else:
                # Standard paragraph size.
                # If adding it exceeds 600 words, flush first
                if len(accumulator_words) + len(para_words) > 600:
                    if accumulator_words:
                        chunk_text = build_chunk(accumulator_words)
                        chunk_topics = rule_based_topics(chunk_text)
                        primary_topic = chunk_topics[0] if chunk_topics else (global_profile["topics"][0] if global_profile.get("topics") else "General")
                        
                        chunks.append({
                            "chunk": chunk_text,
                            "metadata": {
                                "file_name": page["file_name"],
                                "page": chunk_start_page,
                                "section": current_section,
                                "chunk_id": f"{page['file_name']}_chunk_{chunk_index}",
                                "chunk_index": chunk_index,
                                "word_count": len(accumulator_words),
                                "topic": primary_topic,
                                "document_title": doc_title,
                                "document_hash": doc_hash
                            }
                        })
                        chunk_index += 1
                        overlap_size = min(75, max(50, len(accumulator_words) // 8))
                        accumulator_words = accumulator_words[-overlap_size:]
                    
                    chunk_start_page = page_num
                
                # If accumulator is empty, set start page to current page
                if not accumulator_words:
                    chunk_start_page = page_num
                    
                accumulator_words.extend(para_words)
                
    # Flush remaining words in accumulator
    if accumulator_words:
        chunk_text = build_chunk(accumulator_words)
        chunk_topics = rule_based_topics(chunk_text)
        primary_topic = chunk_topics[0] if chunk_topics else (global_profile["topics"][0] if global_profile.get("topics") else "General")
        
        chunks.append({
            "chunk": chunk_text,
            "metadata": {
                "file_name": pages[-1]["file_name"],
                "page": chunk_start_page,
                "section": current_section,
                "chunk_id": f"{pages[-1]['file_name']}_chunk_{chunk_index}",
                "chunk_index": chunk_index,
                "word_count": len(accumulator_words),
                "topic": primary_topic,
                "document_title": doc_title,
                "document_hash": doc_hash
            }
        })
        
    logger.info(f"Generated {len(chunks)} semantic chunks for '{doc_title}'.")
    return chunks
