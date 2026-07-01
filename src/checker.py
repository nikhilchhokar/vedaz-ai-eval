from typing import List, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from src.models import Conversation
from src.safety import run_rule_engine, run_llm_judge
from src.config import COSINE_SIMILARITY_THRESHOLD

# Initialize small, fast production bi-encoder mapping model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def verify_structural_integrity(conversation: Conversation) -> List[str]:
    """Validates structural balance, role cadence, and non-empty components"""
    violations = []
    msgs = conversation.messages
    
    if not msgs:
        return ["Conversation message list is empty."]
    if msgs[0].role != "system":
        return ["First turn initialization error: Must be system instruction role."]
        
    expected = "user"
    for idx, msg in enumerate(msgs[1:], start=1):
        if msg.role not in ["user", "assistant"]:
            violations.append(f"Turn {idx}: Invalid role '{msg.role}' parsed.")
        if msg.role != expected:
            violations.append(f"Turn {idx}: Broken dialog cadence. Expected '{expected}', got '{msg.role}'.")
        if not msg.content.strip():
            violations.append(f"Turn {idx}: Found empty text content string.")
        expected = "assistant" if expected == "user" else "user"
        
    return violations

def scan_semantic_duplicates(conversations: List[Conversation]) -> List[str]:
    """Calculates dense vector embeddings to flag near-duplicate items"""
    if len(conversations) < 2:
        return []
    
    text_corpuses = [" ".join([m.content for m in c.messages]) for c in conversations]
    embeddings = embedding_model.encode(text_corpuses)
    sim_matrix = cosine_similarity(embeddings)
    
    duplicate_logs = []
    for i in range(len(conversations)):
        for j in range(i + 1, len(conversations)):
            if sim_matrix[i][j] >= COSINE_SIMILARITY_THRESHOLD:
                duplicate_logs.append(f"Indices [{i}] and [{j}] are semantic duplicates ({sim_matrix[i][j]:.3f})")
    return duplicate_logs