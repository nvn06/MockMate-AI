import os
from utils import get_logger, get_groq_client

# Configure logging
logger = get_logger("MockMate.question_generator")

def generate_question(context: str, difficulty: str, interview_type: str = "Technical", candidate_topic: str = "Software Engineer") -> str:
    """
    Generate one mock interview question grounded strictly in the retrieved context,
    customized by difficulty, format, and candidate topic.
    
    Args:
        context (str): Retrieved reference context text chunk.
        difficulty (str): Difficulty level (Easy, Medium, Hard).
        interview_type (str): Question format (Placement Interview, Technical Interview, HR, MCQ, 
                                 Conceptual, Scenario Based, Coding Discussion, Viva).
        candidate_topic (str): Candidate's role or topic.
        
    Returns:
        str: Generated interview question.
    """
    logger.info(f"Generating question: Topic='{candidate_topic}', Format='{interview_type}', Difficulty='{difficulty}'")
    
    client = get_groq_client()
    if client is None:
        logger.error("Groq API client is not initialized due to missing API key.")
        fallback = f"Describe the core concepts of {candidate_topic} related to your studies, focusing on principles at an {difficulty} level."
        return fallback

    # Customize instructions based on interview type format
    format_instructions = ""
    if interview_type == "MCQ":
        format_instructions = (
            "Output format: Multiple Choice Question (MCQ).\n"
            "Rules for MCQ:\n"
            "- Provide exactly ONE question text.\n"
            "- List exactly 4 options: A), B), C), D).\n"
            "- Do NOT append the correct answer inside the question text or options. Keep the correct answer hidden.\n"
            "- The options must be plausible and test technical accuracy."
        )
    elif interview_type == "Coding Discussion":
        format_instructions = (
            "Output format: Coding/Algorithm discussion question.\n"
            "- Ask the candidate to write, explain, analyze, or optimize code based on the context.\n"
            "- Prompt for trade-offs, complexity analysis (Big O), or code refactoring."
        )
    elif interview_type == "Scenario Based":
        format_instructions = (
            "Output format: Scenario-based or case study question.\n"
            "- Present a hypothetical real-world issue, system architecture decision, or design trade-off based on the context.\n"
            "- Ask the candidate how they would troubleshoot, design, or solve this scenario."
        )
    elif interview_type == "HR":
        format_instructions = (
            "Output format: HR / Behavioral question.\n"
            "- Focus on communication, team dynamics, conflict resolution, project management, or soft skills based on the context's themes."
        )
    elif interview_type == "Viva":
        format_instructions = (
            "Output format: Viva (oral examination) question.\n"
            "- Ask a direct, concise, conceptual question designed for quick verbal answers.\n"
            "- Avoid multi-part complexity."
        )
    else:
        # Placement Interview, Technical Interview, Conceptual
        format_instructions = (
            "Output format: Standard technical interview question.\n"
            "- Ask for core definitions, system design, architectural explanations, or structural operations described in the context."
        )

    system_instruction = (
        "You are an expert technical interviewer AI. Your task is to generate one interview question based "
        "strictly on the provided reference context. You must adhere to the following rules:\n"
        "1. STRICT GROUNDING: Use ONLY the provided reference context. Do NOT rely on prior knowledge, outside assumptions, or external facts. Every fact in your question must be directly verifiable in the reference context.\n"
        "2. SINGLE QUESTION: Output exactly one interview question. Do not include introductory text, conversational filler, or explanations.\n"
        "3. DIFFICULTY: Adapt the question complexity to the requested difficulty level:\n"
        "   - Easy: Basic conceptual understanding, definitions, or core principles.\n"
        "   - Medium: Conceptual explanation + how/why it works, simple comparisons, or applications.\n"
        "   - Hard: Deeper technical analysis, troubleshooting, edge-cases, trade-offs, or hands-on scenario design.\n"
        "4. FORMAT ALIGNMENT: Follow the formatting rules specified for the selected interview style.\n"
        "5. TOPIC LIMIT: Generate questions ONLY related to the detected topic: " + candidate_topic + ".\n"
        "6. NO RELEVANT CONTEXT fallback: If the provided reference context does not contain relevant information to generate a question for " + candidate_topic + ", or if the context is empty/unrelated, you MUST return exactly this string: 'NO_CONTEXT_AVAILABLE'. Do not make up a question."
    )
    
    user_prompt = f"""
---
RETRIEVED REFERENCE CONTEXT:
{context}
---
CANDIDATE TOPIC / ROLE: {candidate_topic}
INTERVIEW STYLE / FORMAT: {interview_type}
DIFFICULTY LEVEL: {difficulty}

---
FORMATTING RULES:
{format_instructions}

Please generate the mock interview question now. Follow all system rules strictly. If the context is irrelevant, return 'NO_CONTEXT_AVAILABLE'.
"""

    try:
        logger.info("Sending request to Groq API (llama-3.1-8b-instant) for formatted question generation...")
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.5,
            max_tokens=300
        )
        question = response.choices[0].message.content.strip()
        logger.info(f"Successfully generated question of type '{interview_type}'.")
        return question
    except Exception as e:
        logger.error(f"Error calling Groq API for question generation: {e}")
        # Return a fallback question grounded in the topic/difficulty
        fallback = f"Describe the core architectural concepts of {candidate_topic} and how they are applied at an {difficulty} level."
        return fallback