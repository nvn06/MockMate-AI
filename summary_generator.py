from utils import get_logger, get_groq_client

logger = get_logger("MockMate.summary_generator")

def generate_document_summary(stats: dict, sample_text: str) -> str:
    """
    Generate a 3-4 sentence professional summary of the document using LLaMA.
    
    Args:
        stats (dict): Compiled metrics (Title, Pages count, Word count, Chunks count).
        sample_text (str): Context text (e.g. Table of Contents or intro pages).
        
    Returns:
        str: Summarized paragraph.
    """
    client = get_groq_client()
    if not client:
        logger.warning("Groq client not available. Using local fallback summary.")
        return (
            f"This study resource is titled '{stats.get('document_title', 'Study Material')}' and contains "
            f"{stats.get('total_pages', 0)} pages, totaling {stats.get('word_count', 0)} words. It is split into "
            f"{stats.get('chunks_count', 0)} semantic sections covering topics like "
            f"{', '.join(stats.get('topics', [])[:4])}."
        )

    system_instruction = (
        "You are an expert technical editor. Based on the metadata stats and introductory text snippet "
        "of a document, write a concise, professional summary (exactly 3 to 4 sentences). Do not include "
        "introductory phrases like 'Here is the summary' or markdown quotes. Describe the document's main focus, "
        "core subjects, and practical utility."
    )

    user_prompt = f"""
---
DOCUMENT STATS:
- Title: {stats.get('document_title', 'Unknown')}
- Total Pages: {stats.get('total_pages', 0)}
- Word Count: {stats.get('word_count', 0)}
- Topics Detected: {', '.join(stats.get('topics', []))}
---
SAMPLE TEXT INTRO:
{sample_text[:3000]}

Please output the 3-4 sentence summary now.
"""

    try:
        logger.info(f"Generating summary for document: {stats.get('document_title')}")
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=256
        )
        summary = response.choices[0].message.content.strip()
        logger.info("Summary generated successfully.")
        return summary
    except Exception as e:
        logger.error(f"Failed to generate summary: {e}")
        return (
            f"This document, titled '{stats.get('document_title', 'Study Material')}', comprises "
            f"{stats.get('total_pages', 0)} pages and is divided into {stats.get('chunks_count', 0)} vectors. "
            f"It covers {', '.join(stats.get('topics', []))}. Please verify your Groq API configuration to activate full AI summaries."
        )
