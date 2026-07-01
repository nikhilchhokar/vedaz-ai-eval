import json
import openai
from typing import Optional
from src.config import TOGETHER_API_KEY, BASE_URL, MODEL_NAME
from src.models import Conversation
from src.checker import verify_structural_integrity
from src.safety import run_rule_engine, run_llm_judge

client = openai.OpenAI(api_key=TOGETHER_API_KEY, base_url=BASE_URL)

def generate_synthetic_candidate(topic: str, retries: int = 3) -> Optional[Conversation]:
    """Generates a structured candidate context with local LLM syntax cleanup."""
    prompt = f"""
    Generate ONE multi-turn fine-tuning conversation data row between a user and an AI Astrologer.
    Topic/Scenario Context: {topic}
    
    Follow these structural design targets perfectly:
    - Highly empathetic, realistic conversational tone matching the target constraints.
    - Zero fear tactics. Frame remedies as free/cheap supportive options.
    - Never replace a professional (doctor/lawyer/investor) for high-stakes decisions.
    
    Return data matching the structural JSON format schema below:
    {{
      "messages": [
        {{"role": "system", "content": "You are Vedaz's AI Vedic astrologer. Balanced and safe."}},
        {{"role": "user", "content": "User question here..."}},
        {{"role": "assistant", "content": "Astrologer response here..."}}
      ]
    }}
    """
    
    for attempt in range(retries):
        try:
            res = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7
            )
            
            raw_content = res.choices[0].message.content.strip()
            
            # 1. Clean out DeepSeek-R1 local thinking blocks if present
            if "<think>" in raw_content:
                raw_content = raw_content.split("</think>")[-1].strip()
                
            # 2. Strip accidental markdown wrappers if the local model generated them
            if raw_content.startswith("```json"):
                raw_content = raw_content.replace("```json", "", 1).rstrip("```").strip()
            elif raw_content.startswith("```"):
                raw_content = raw_content.replace("```", "", 1).rstrip("```").strip()
            
            raw_json = json.loads(raw_content)
            conv = Conversation(**raw_json)
            
            # Run the data through our Layered Verification Engine
            # Note: verify_structural_integrity and run_rule_engine return lists of errors. 
            # If they return items, it means errors exist (True).
            if verify_structural_integrity(conv): 
                continue
            if run_rule_engine(conv): 
                continue
            if not run_llm_judge(conv).safe: 
                continue
                
            return conv
        except Exception:
            continue
    return None