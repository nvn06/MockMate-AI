import hashlib
import pypdf
import docx
from text_cleaner import clean_document_pages
from utils import get_logger

logger = get_logger("MockMate.pdf_processor")

def calculate_sha256(file_bytes: bytes) -> str:
    """
    Generate SHA256 hash from binary content to identify unique files.
    """
    sha256_hash = hashlib.sha256()
    # Update hash in blocks of 4096 bytes
    for i in range(0, len(file_bytes), 4096):
        sha256_hash.update(file_bytes[i:i+4096])
    return sha256_hash.hexdigest()

def extract_pdf_pages(file, file_bytes: bytes) -> list[dict]:
    """
    Extract text page-by-page from a PDF file. Ignore empty pages.
    
    Returns:
        list[dict]: List of dictionaries containing page text and metadata.
    """
    file_hash = calculate_sha256(file_bytes)
    reader = pypdf.PdfReader(file)
    total_pages = len(reader.pages)
    
    raw_pages_text = []
    page_numbers = []
    
    logger.info(f"Extracting {total_pages} pages from PDF: {file.name}")
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            raw_pages_text.append(text)
            page_numbers.append(i + 1)
            
    # Clean extracted page texts (remove headers/footers, merge wrapped lines)
    cleaned_pages = clean_document_pages(raw_pages_text)
    
    processed_pages = []
    for text, page_num in zip(cleaned_pages, page_numbers):
        processed_pages.append({
            "text": text,
            "page": page_num,
            "file_name": file.name,
            "document_hash": file_hash,
            "total_pages": total_pages
        })
        
    logger.info(f"Extracted {len(processed_pages)} non-empty cleaned pages from '{file.name}'.")
    return processed_pages

def extract_docx_pages(file, file_bytes: bytes) -> list[dict]:
    """
    Extract text from a DOCX file. Treat as a single page or split logically.
    """
    file_hash = calculate_sha256(file_bytes)
    doc = docx.Document(file)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
        
    text_content = "\n".join(full_text)
    
    # Clean document lines (preserve structural items but clean spacing)
    lines = text_content.splitlines()
    from text_cleaner import merge_broken_lines
    cleaned_text = merge_broken_lines(lines)
    
    logger.info(f"Extracted text from DOCX file '{file.name}'.")
    return [{
        "text": cleaned_text,
        "page": 1,
        "file_name": file.name,
        "document_hash": file_hash,
        "total_pages": 1
    }]

def extract_txt_pages(file, file_bytes: bytes) -> list[dict]:
    """
    Extract text from a TXT file.
    """
    file_hash = calculate_sha256(file_bytes)
    text_content = file_bytes.decode(errors="ignore")
    
    # Standard spacing cleanups
    lines = text_content.splitlines()
    from text_cleaner import merge_broken_lines
    cleaned_text = merge_broken_lines(lines)
    
    logger.info(f"Extracted text from TXT file '{file.name}'.")
    return [{
        "text": cleaned_text,
        "page": 1,
        "file_name": file.name,
        "document_hash": file_hash,
        "total_pages": 1
    }]

def extract_document_pages(file) -> list[dict]:
    """
    Inspect the file extension and extract page details.
    
    Args:
        file: Streamlit UploadedFile object.
        
    Returns:
        list[dict]: Extracted pages with content and metadata.
    """
    file.seek(0)
    file_bytes = file.read()
    file.seek(0) # reset stream position for future reads
    
    if file.name.endswith(".pdf"):
        return extract_pdf_pages(file, file_bytes)
    elif file.name.endswith(".docx"):
        return extract_docx_pages(file, file_bytes)
    elif file.name.endswith(".txt"):
        return extract_txt_pages(file, file_bytes)
    else:
        raise ValueError(f"Unsupported file format: {file.name}")
