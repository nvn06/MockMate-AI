# MockMate AI – Intelligent Mock Interview Platform

## Overview

MockMate AI is an AI-powered mock interview platform that generates personalized, topic-grounded interview questions from a candidate's study materials and provides automated feedback using a structured scoring rubric. 

By leveraging **Retrieval-Augmented Generation (RAG)**, **ChromaDB**, and **LLaMA 3.1 (via Groq API)**, the system delivers context-aware mock interviews tailored directly to candidate materials. The upgraded edition is refactored into modular Python blocks and integrates advanced PDF text cleanups, paragraph-level semantic chunking, duplicate hashing, and a neural Cross-Encoder re-ranking retrieval search.

---

## Refactored Modular Architecture

The codebase is refactored into a modular structure to separate processing, database, retrieval, and UI layers:

*   **[utils.py](file:///d:/Projects/AI-Mock-Interviewer/utils.py):** Centralizes logging setup and handles safe Groq client initialization to prevent app crashes on missing API keys.
*   **[text_cleaner.py](file:///d:/Projects/AI-Mock-Interviewer/text_cleaner.py):** Implements algorithms to identify and remove recurring headers, footers, and page numbers, merge wrapped lines, and preserve formatting elements (tables, code blocks, bullet points).
*   **[pdf_processor.py](file:///d:/Projects/AI-Mock-Interviewer/pdf_processor.py):** Reads binary document files page-by-page, computes file SHA256 hashes, and constructs page text dictionaries.
*   **[topic_detector.py](file:///d:/Projects/AI-Mock-Interviewer/topic_detector.py):** Leverages LLaMA 3.1 to analyze document intro contents to detect Title, Chapters, Topics, and Keywords, falling back to local rule-based regex patterns if offline.
*   **[chunking.py](file:///d:/Projects/AI-Mock-Interviewer/chunking.py):** Implements paragraph-level semantic chunking targeting 400–600 words with 50–75 words overlap, splitting chunk boundaries dynamically when a heading line is detected.
*   **[summary_generator.py](file:///d:/Projects/AI-Mock-Interviewer/summary_generator.py):** Generates document statistics and compiles a short, professional summary profile using LLaMA.
*   **[vector_store.py](file:///d:/Projects/AI-Mock-Interviewer/vector_store.py):** Interfaces with ChromaDB PersistentClient to index multi-field metadata records (`file_name`, `page`, `section`, `topic`, `document_hash`, etc.) and support duplicate checks.
*   **[retrieval.py](file:///d:/Projects/AI-Mock-Interviewer/retrieval.py):** Implements neural re-ranking using the lightweight `cross-encoder/ms-marco-MiniLM-L-6-v2` model blended with lexical overlap metrics and topic boosts.
*   **[question_generator.py](file:///d:/Projects/AI-Mock-Interviewer/question_generator.py):** Generates tailored mock questions supporting a variety of styles (Placement, MCQ, Coding Discussion, Scenario-Based, HR, Conceptual, Viva).
*   **[evaluation.py](file:///d:/Projects/AI-Mock-Interviewer/evaluation.py):** Formats structured candidate answer evaluations in JSON schemas.
*   **[app.py](file:///d:/Projects/AI-Mock-Interviewer/app.py):** Oversees the Streamlit frontend layout, tabs navigation, processing status logs, and results cards.

---

## Detailed Ingestion & RAG Workflow

```mermaid
sequence diagram
    actor Candidate
    participant UI as Streamlit App (app.py)
    participant Processor as PDF Processor
    participant Cleaner as Text Cleaner
    participant Detector as Topic Detector
    participant Chunker as Semantic Chunker
    participant DB as ChromaDB
    participant ReRank as Neural Re-ranker
    participant Groq as LLaMA 3.1 (Groq API)

    %% Document Processing & Indexing Phase
    Candidate->>UI: Upload document file (.pdf, .docx, .txt)
    UI->>Processor: calculate_sha256()
    UI->>DB: is_hash_indexed(file_hash)?
    alt Document already exists in DB
        DB-->>UI: Duplicate found (skip indexing)
        UI-->>Candidate: Alert "Document already exists"
    else Document is unique
        DB-->>UI: No duplicate
        UI->>Processor: extract_document_pages(file)
        Processor->>Cleaner: clean_document_pages() (remove headers/footers)
        Cleaner-->>Processor: Cleaned page text list
        Processor-->>UI: Structured page list
        UI->>Detector: detect_document_profile(sample_intro)
        Detector-->>UI: Document Outline (Title, Chapters, Topics)
        UI->>Chunker: create_semantic_chunks(pages, profile)
        Chunker-->>UI: 400-600 word chunks list
        UI->>DB: store_chunks_data(chunks_data)
        DB-->>UI: Index success
        UI->>UI: Render Document Statistics & Performance Dashboard
    end

    %% Mock Interview / Search Phase
    Candidate->>UI: Set Mock Settings (Difficulty, Style, Topic Filter)
    UI->>ReRank: retrieve_and_rerank(query, where_filter)
    ReRank->>DB: query_vector_store()
    DB-->>ReRank: Top-15 candidates
    ReRank->>ReRank: Apply Cross-Encoder + Keyword blended re-ranking
    ReRank-->>UI: Top-5 re-ranked chunks
    UI->>Groq: generate_question(context, difficulty, style, topic)
    Groq-->>UI: Grounded interview question
    UI-->>Candidate: Display question & RAG Debug Panel
```

---

## Key Features

1.  **Smart Semantic Chunking:** Paragraph-level text grouping that respects sentence boundaries and splits dynamically at heading titles to maximize context relevance.
2.  **Neural Re-ranking Pipeline:** Blends cosine vector similarity, neural Cross-Encoder ranking (`ms-marco-MiniLM-L-6-v2`), keyword overlap ratios, and matching topic boosts.
3.  **Advanced Layout Cleaning:** Automatically identifies and removes repeating headers and footers across pages, cleans page numbers, and reconstructs wrapped lines.
4.  **SHA256 Duplicate Check:** Computes binary hashes before indexing to prevent duplicate document entries.
5.  **Search Inside PDF Tab:** Dedicated semantic search panel to search keywords or conceptual definitions and view rank, scores, page numbers, and file sources.
6.  **Interactive Performance Statistics:** Displays clean pages count, processing duration, and active document summary details upon ingestion.
7.  **Custom Question Configuration:** Customize difficulty levels and interview styles (MCQ options, coding optimization, viva conceptual queries, scenario-based system design, or HR soft skills).

---

## Setup & Running

### 1. Configure Secrets
Create a `.streamlit` folder in the project root and add a `secrets.toml` file containing your Groq API key:
```toml
# .streamlit/secrets.toml
GROQ_API_KEY = "your_groq_api_key_here"
```

### 2. Run the Application
Launch the Streamlit app:
```bash
streamlit run app.py
```

### 3. Open local browser
Navigate to: `http://localhost:8501`
