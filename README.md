# MockMate AI – Intelligent Mock Interview Platform

## Overview

MockMate AI is an AI-powered mock interview platform that generates personalized interview questions from a candidate's own study materials and provides automated evaluation with detailed feedback. By leveraging Retrieval-Augmented Generation (RAG) and LLaMA 3.1, the system delivers context-aware interview experiences that closely resemble real technical interviews.

## Objective

The primary objective of this project is to create a personalized and intelligent mock interview system that generates interview questions from user-provided learning resources and evaluates responses automatically. The platform eliminates dependence on static question banks and manual interviewers while providing targeted preparation for candidates.

## Features

* Upload study materials in PDF, DOCX, or TXT format
* AI-generated interview questions based on uploaded content
* Multiple difficulty levels: Beginner, Intermediate, and Advanced
* Automated answer evaluation using a structured scoring rubric
* Detailed feedback including strengths, weaknesses, and improvement suggestions
* Real-time score tracking through an interactive Streamlit interface
* Fast semantic document retrieval using vector embeddings

## Methodology

The system follows a Retrieval-Augmented Generation (RAG) architecture:

1. The user uploads a document containing study material.
2. The document is divided into overlapping chunks of approximately 500 characters.
3. Each chunk is converted into vector embeddings using the all-MiniLM-L6-v2 Sentence Transformer model.
4. The embeddings are stored in ChromaDB for efficient similarity search.
5. Relevant document chunks are retrieved when generating interview questions.
6. Retrieved content is provided as context to the Groq-hosted LLaMA 3.1-8B model.
7. The model generates context-aware interview questions based on the selected difficulty level.
8. Candidate responses are evaluated using the same LLM against a predefined assessment rubric.
9. The system returns:

   * Score (0–10)
   * Strengths
   * Weaknesses
   * Improvement Suggestions

## Technology Stack

* Frontend: Streamlit
* LLM: LLaMA 3.1-8B (Groq API)
* Embedding Model: all-MiniLM-L6-v2
* Vector Database: ChromaDB
* Language: Python
* Framework: Retrieval-Augmented Generation (RAG)

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/MockMate-AI.git
cd MockMate-AI
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Key Outcomes

* Generates document-grounded interview questions instead of generic questions.
* Provides structured and actionable feedback.
* Requires no GPU or model training, making deployment simple and cost-effective.
* Runs efficiently on standard laptop hardware.
* Produces evaluation scores aligned with answer quality, where comprehensive responses generally achieve higher scores and incomplete responses receive lower scores.

## Future Enhancements

* Voice-based mock interviews
* Resume-based question generation
* Interview performance analytics dashboard
* Multi-round interview simulations
* Domain-specific interview modes

## Conclusion

MockMate AI demonstrates how Retrieval-Augmented Generation and Large Language Models can be combined to create an effective, personalized, and scalable interview preparation platform. The system enables candidates to practice with relevant questions, receive immediate feedback, and improve their interview performance through continuous learning.
