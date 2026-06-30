import re
import json
from utils import get_logger, get_groq_client

logger = get_logger("MockMate.topic_detector")

# Detailed topic-specific keywords for frequency counting
TOPIC_KEYWORDS = {
    "Python": [
        r'\bpython\b', r'\bdef\s+\w+\b', r'\bimport\s+\w+\b', r'\bdecorator\b', r'\bgenerator\b',
        r'\blambda\b', r'\bpandas\b', r'\bnumpy\b', r'\bstreamlit\b', r'\bclass\s+\w+\b',
        r'\bself\b', r'\b__init__\b', r'\bkwargs\b', r'\bdict\b', r'\blist\b', r'\btuple\b',
        r'\bpep-8\b', r'\b__main__\b', r'\bprint\('
    ],
    "Operating Systems": [
        r'\boperating system\b', r'\bdeadlock\b', r'\bprocess synchronization\b',
        r'\bpaging\b', r'\bvirtual memory\b', r'\bsemaphore\b', r'\bmutex\b',
        r'\bthread\b', r'\bprocess\b', r'\bscheduling\b', r'\bcontext switch\b',
        r'\bsignal\b', r'\bi/o\b', r'\bfilesystem\b', r'\bipc\b', r'\bkernel\b'
    ],
    "DBMS": [
        r'\bdbms\b', r'\bdatabase\b', r'\bsql\b', r'\bnosql\b', r'\bnormalization\b',
        r'\bacid transaction\b', r'\bschema\b', r'\bjoin\b', r'\bindex\b', r'\bforeign key\b',
        r'\bprimary key\b', r'\bquery\b', r'\bselect\b', r'\brelation\b', r'\btransaction\b'
    ],
    "Computer Networks": [
        r'\bcomputer network\b', r'\btcp\b', r'\bip\b', r'\bdns\b', r'\budp\b',
        r'\bhttp\b', r'\brouting\b', r'\bsocket\b', r'\bsubnet\b', r'\bipv4\b',
        r'\bipv6\b', r'\bosi layer\b', r'\bport\b', r'\bprotocol\b', r'\bpacket\b',
        r'\bmac address\b', r'\bswitch\b', r'\brouter\b', r'\bip address\b'
    ],
    "Java": [
        r'\bjava\b', r'\bjvm\b', r'\bjre\b', r'\bspring boot\b', r'\bmultithreading\b',
        r'\bpublic static void main\b', r'\bclass\s+\w+\b', r'\binterface\b', r'\bgarbage collection\b'
    ],
    "OOP": [
        r'\boop\b', r'\bobject oriented\b', r'\bencapsulation\b', r'\bpolymorphism\b',
        r'\binheritance\b', r'\babstraction\b', r'\bclass\s+\w+\b', r'\binterface\b'
    ],
    "Machine Learning": [
        r'\bmachine learning\b', r'\bsupervised\b', r'\bunsupervised\b', r'\bregression\b',
        r'\bclassification\b', r'\bneural network\b', r'\boverfitting\b', r'\bgradient descent\b',
        r'\bdataset\b', r'\bmodel training\b'
    ],
    "AI": [
        r'\bartificial intelligence\b', r'\bai\b', r'\bdeep learning\b', r'\bllm\b',
        r'\btransformer\b', r'\bnlp\b', r'\bvector search\b', r'\brag\b', r'\bgpt\b',
        r'\battention mechanism\b'
    ],
    "Cloud": [
        r'\bcloud\b', r'\baws\b', r'\bdocker\b', r'\bkubernetes\b', r'\bmicroservices\b',
        r'\bserverless\b', r'\bs3\b', r'\bec2\b', r'\bcontainer\b', r'\bdevops\b'
    ],
    "Data Structures": [
        r'\bdata structure\b', r'\barray\b', r'\blinked list\b', r'\bstack\b',
        r'\bqueue\b', r'\bbinary tree\b', r'\bheap\b', r'\bgraph\b', r'\bhash table\b',
        r'\btree\b'
    ],
    "Algorithms": [
        r'\balgorithm\b', r'\brecursion\b', r'\bsorting\b', r'\bbinary search\b',
        r'\bdijkstra\b', r'\bdynamic programming\b', r'\bcomplexity\b', r'\bbig o\b',
        r'\bsearch\b'
    ]
}

def rule_based_dominant_topic(full_text: str) -> str:
    """
    Count keyword occurrences across the complete document text to choose the dominant topic.
    """
    scores = {}
    for topic, patterns in TOPIC_KEYWORDS.items():
        score = 0
        for pattern in patterns:
            matches = len(re.findall(pattern, full_text, re.IGNORECASE))
            score += matches
        if score > 0:
            scores[topic] = score
            
    if not scores:
        return "General"
        
    dominant = max(scores, key=scores.get)
    logger.info(f"Complete document topic analysis scores: {scores}. Selected Dominant: {dominant}")
    return dominant

def rule_based_topics(text: str) -> list[str]:
    """
    Legacy helper. Returns sorted topic list based on text occurrences.
    """
    scores = {}
    for topic, patterns in TOPIC_KEYWORDS.items():
        score = 0
        for pattern in patterns:
            score += len(re.findall(pattern, text, re.IGNORECASE))
        if score > 0:
            scores[topic] = score
            
    return [t for t, count in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

def detect_document_profile(intro_text: str, full_text: str, filename: str) -> dict:
    """
    Call Groq LLaMA 3.1 to extract the high-level outline of the document from the table of contents.
    The primary topic is computed using full-document rule frequency mapping to guarantee technical accuracy.
    """
    # 3. Choose the dominant topic using keyword counts on the complete text
    dominant_topic = rule_based_dominant_topic(full_text)
    
    client = get_groq_client()
    if not client:
        logger.warning("Groq client not available. Using local rule-based fallback for document profiling.")
        return {
            "document_title": filename.rsplit(".", 1)[0].replace("_", " ").title(),
            "chapters": ["General Content"],
            "topics": [dominant_topic],
            "subtopics": [],
            "keywords": ["study material"]
        }

    system_instruction = (
        "You are an expert academic cataloger. Analyze the provided text snippet (usually the Table of Contents "
        "or preface pages of a study resource) and return a structured JSON profile describing the document. "
        "You must output ONLY a valid JSON object matching the schema below. Do not include markdown wraps or filler.\n\n"
        "Schema:\n"
        "{\n"
        '  "document_title": "Clean, human-readable title",\n'
        '  "chapters": ["Chapter 1: Name", "Chapter 2: Name", ...],\n'
        '  "subtopics": ["Paging", "Thread safety", ...],\n'
        '  "keywords": ["mutex", "virtual memory", ...]\n'
        "}"
    )

    user_prompt = f"""
Filename: {filename}
Text Snippet:
{intro_text[:4000]}

Please extract the document profile JSON now.
"""

    try:
        logger.info("Calling Groq API to detect document profile...")
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=512
        )
        raw_output = response.choices[0].message.content.strip()
        
        cleaned = raw_output
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
            
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
            
        profile = json.loads(cleaned)
        
        # Merge with dominant topic
        profile["topics"] = [dominant_topic]
        
        if "document_title" not in profile or not profile["document_title"]:
            profile["document_title"] = filename.rsplit(".", 1)[0].replace("_", " ").title()
        if "chapters" not in profile or not isinstance(profile["chapters"], list):
            profile["chapters"] = ["General Content"]
        if "subtopics" not in profile:
            profile["subtopics"] = []
        if "keywords" not in profile:
            profile["keywords"] = []
            
        logger.info(f"Detected profile for '{filename}': Title='{profile['document_title']}', Dominant Topic='{dominant_topic}'")
        return profile
    except Exception as e:
        logger.error(f"Error detecting document profile via Groq: {e}. Falling back to rules.")
        return {
            "document_title": filename.rsplit(".", 1)[0].replace("_", " ").title(),
            "chapters": ["General Content"],
            "topics": [dominant_topic],
            "subtopics": [],
            "keywords": ["study material"]
        }

def find_active_section(chunk_text: str, chapters: list[str]) -> str:
    """
    Search a text chunk to determine which chapter or heading matches best.
    """
    if not chapters or chapters == ["General Content"]:
        return "General Content"
        
    for ch in chapters:
        clean_ch = re.sub(r'^(chapter\s+\d+[:\-\.]?|ch\s+\d+[:\-\.]?)', '', ch, flags=re.IGNORECASE).strip()
        if not clean_ch:
            continue
            
        pattern = r'\b' + re.escape(clean_ch) + r'\b'
        if re.search(pattern, chunk_text, re.IGNORECASE):
            return ch
            
    return "General Content"
