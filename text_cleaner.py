import re
from collections import Counter
from utils import get_logger

logger = get_logger("MockMate.text_cleaner")

def identify_headers_footers(pages_text: list[str], threshold_ratio: float = 0.3) -> tuple[set[str], set[str]]:
    """
    Scan page lines across multiple pages to detect recurring headers and footers.
    Any line appearing at the top/bottom on >= threshold_ratio of pages is flagged.
    
    Args:
        pages_text (list[str]): Raw text of each page.
        threshold_ratio (float): Ratio of pages on which a line must appear to be considered header/footer.
        
    Returns:
        tuple[set[str], set[str]]: Detected header lines, footer lines.
    """
    if len(pages_text) < 3:
        # Too few pages to establish recurrence patterns
        return set(), set()
        
    header_candidates = []
    footer_candidates = []
    
    for page in pages_text:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        if not lines:
            continue
            
        # Top 2 lines are header candidates
        header_candidates.extend(lines[:2])
        # Bottom 2 lines are footer candidates
        footer_candidates.extend(lines[-2:])
        
    total_pages = len(pages_text)
    threshold = max(2, int(total_pages * threshold_ratio))
    
    headers = {line for line, count in Counter(header_candidates).items() if count >= threshold}
    footers = {line for line, count in Counter(footer_candidates).items() if count >= threshold}
    
    # Do not treat page numbers (just digits) as headers/footers here (handled separately)
    headers = {h for h in headers if not h.isdigit() and len(h) > 2}
    footers = {f for f in footers if not f.isdigit() and len(f) > 2}
    
    logger.info(f"Detected {len(headers)} recurring headers and {len(footers)} footers across {total_pages} pages.")
    return headers, footers

def clean_page_lines(text: str, headers: set[str], footers: set[str]) -> list[str]:
    """
    Remove headers, footers, page numbers, and standardize spacing on individual lines.
    """
    lines = text.splitlines()
    cleaned_lines = []
    
    # Patterns for page numbers: "Page 1", "Page 1 of 10", "1 / 10", "[- 1 -]"
    page_num_patterns = [
        r'(?i)^\s*page\s+\d+(\s+of\s+\d+)?\s*$',
        r'^\s*\d+\s*/\s*\d+\s*$',
        r'^\s*\[?\s*-\s*\d+\s*-\s*\]?\s*$',
        r'^\s*\d+\s*$'
    ]
    
    for idx, line in enumerate(lines):
        trimmed = line.strip()
        if not trimmed:
            cleaned_lines.append("")
            continue
            
        # Skip recurring headers & footers
        if trimmed in headers or trimmed in footers:
            continue
            
        # Skip page numbers
        is_page_num = False
        for pattern in page_num_patterns:
            if re.match(pattern, trimmed):
                is_page_num = True
                break
        if is_page_num:
            continue
            
        cleaned_lines.append(line)
        
    return cleaned_lines

def is_structural_line(line: str) -> bool:
    """
    Check if a line starts structural formatting (heading, list item, table row, code block, etc.)
    that should NOT be merged with previous text.
    """
    trimmed = line.strip()
    if not trimmed:
        return True
        
    # Markdown headings or list items
    if trimmed.startswith(("#", "*", "-", "•", "+")):
        return True
        
    # Numbered list items (e.g., "1.", "10.2", "a)", "(1)")
    if re.match(r'^(\d+[\.\)]|([a-zA-Z]|\d+)[\)])', trimmed):
        return True
        
    # Code block indicators
    if trimmed.startswith("```"):
        return True
        
    # Table dividers/rows
    if trimmed.startswith("|") or trimmed.startswith("+-"):
        return True
        
    return False

def merge_broken_lines(lines: list[str]) -> str:
    """
    Smart paragraph stitching. Merges wrapped lines together while keeping structural lines separate.
    """
    merged_text = []
    current_paragraph = []
    
    for line in lines:
        stripped = line.strip()
        
        # If line is empty, it's a paragraph boundary
        if not stripped:
            if current_paragraph:
                merged_text.append(" ".join(current_paragraph))
                current_paragraph = []
            merged_text.append("") # Keep empty line
            continue
            
        # If it is a structural line, flush current paragraph and insert line as-is
        if is_structural_line(line):
            if current_paragraph:
                merged_text.append(" ".join(current_paragraph))
                current_paragraph = []
            merged_text.append(line)
            continue
            
        # Check for trailing hyphen
        if current_paragraph and current_paragraph[-1].endswith("-"):
            # Merge hyphenated word: "inter-" and "view" -> "interview"
            # Remove the trailing hyphen and append stripped content directly
            current_paragraph[-1] = current_paragraph[-1][:-1] + stripped
        else:
            # Standard merge with space
            current_paragraph.append(stripped)
            
    if current_paragraph:
        merged_text.append(" ".join(current_paragraph))
        
    return "\n".join(merged_text)

def clean_document_pages(pages_text: list[str]) -> list[str]:
    """
    Main entry point for document cleaning.
    Identifies global headers/footers and processes pages accordingly.
    """
    headers, footers = identify_headers_footers(pages_text)
    
    cleaned_pages = []
    for page in pages_text:
        lines = clean_page_lines(page, headers, footers)
        cleaned_page = merge_broken_lines(lines)
        cleaned_pages.append(cleaned_page)
        
    return cleaned_pages
