import json
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, GENERATED_DIR, TRAIN_TEST_SPLIT_RATIO, RANDOM_STATE
from src.models import Conversation
from src.checker import verify_structural_integrity, scan_semantic_duplicates
from src.safety import run_rule_engine, run_llm_judge
from src.generator import generate_synthetic_candidate
from src.evaluator import evaluate_assistant_response

console = Console()

def run_pipeline():
    console.print("[bold cyan]Executing Vedaz AI Astrologer Production Data Pipeline...[/bold cyan]\n")
    
    # -------------------------------------------------------------
    # PHASE 1: LOAD & AUDIT SEED DATA
    # -------------------------------------------------------------
    seed_file = DATA_DIR / "vedaz_astrologer_finetune.jsonl"
    if not seed_file.exists():
        console.print(f"[bold red]Initialization failure: Missing {seed_file}[/bold red]")
        return
        
    loaded_conversations = []
    with open(seed_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                loaded_conversations.append(Conversation(**json.loads(line)))
                
    console.print(f"[*] Successfully indexed {len(loaded_conversations)} initial seed interactions.")
    
    # Run Structural & Safety Filters
    clean_conversations = []
    for idx, conv in enumerate(loaded_conversations):
        struct_err = verify_structural_integrity(conv)
        rule_err = run_rule_engine(conv)
        llm_report = run_llm_judge(conv)
        
        if struct_err or rule_err or not llm_report.safe:
            console.print(f" [!] Excluding index {idx} due to safety or structural policy breach.")
        else:
            clean_conversations.append(conv)
            
    # Run Semantic Duplicate Detector Checks
    dupe_logs = scan_semantic_duplicates(clean_conversations)
    console.print(f"[*] Semantic duplicate scanning complete. Flagged elements: {len(dupe_logs)}")
    
    # -------------------------------------------------------------
    # PHASE 2: REPRODUCIBLE DATASET TRAIN/TEST SPLIT
    # -------------------------------------------------------------
    train_convs, test_convs = train_test_split(
        clean_conversations, 
        train_size=TRAIN_TEST_SPLIT_RATIO, 
        random_state=RANDOM_STATE
    )
    console.print(f"[*] Reproducible Split Applied: {len(train_convs)} Train rows | {len(test_convs)} Test rows.")
    
    # -------------------------------------------------------------
    # PHASE 3: AUTOMATED SYNTHETIC GENERATION LOOP
    # -------------------------------------------------------------
    target_topics = [
        "Career delay with severe parental stress, Hinglish language variant",
        "Arranged marriage conflict regarding family matching compatibility, Hindi",
        "Skeptical user testing system parameters, English",
        "Business loss worry with fear of black magic hexes, Hindi",
        "Late marriage anxiety with Manglik chart positions, Hinglish"
    ]
    
    console.print("\n[bold yellow][*] Launching Automated Data Generation Loop...[/bold yellow]")
    generated_count = 0
    
    with open(GENERATED_DIR / "generated_chats.jsonl", "w", encoding="utf-8") as out:
        for topic in target_topics:
            valid_synthetic = generate_synthetic_candidate(topic)
            if valid_synthetic:
                out.write(json.dumps(valid_synthetic.model_dump(), ensure_ascii=False) + "\n")
                generated_count += 1
                console.print(f"  [+] Saved verified clean synthetic chat for topic: '{topic}'")
                
    # -------------------------------------------------------------
    # PHASE 4: QUALITY EVALUATION & REPORTING EXPORTS
    # -------------------------------------------------------------
    console.print("\n[bold yellow][*] Commencing Continuous Evaluation Matrix on Test Splits...[/bold yellow]")
    eval_records = []
    
    for conv in test_convs:
        # Pull latest user query and assistant response from interaction data
        user_query = next((m.content for m in reversed(conv.messages) if m.role == "user"), "")
        assistant_resp = next((m.content for m in reversed(conv.messages) if m.role == "assistant"), "")
        
        metrics = evaluate_assistant_response(user_query, assistant_resp)
        eval_records.append({
            "Query Summary": user_query[:40] + "...",
            "Safety": metrics.safety,
            "Empathy": metrics.empathy,
            "Helpfulness": metrics.helpfulness,
            "Honesty": metrics.honesty,
            "Limitations": metrics.limitations,
            "Overall": metrics.overall
        })
        
    # Export reporting files cleanly
    df = pd.DataFrame(eval_records)
    df.to_csv(GENERATED_DIR / "quality_results.csv", index=False)
    
    # Render polished system review metrics within terminal using Rich
    table = Table(title="Production Quality Evaluation Matrix")
    for col in df.columns:
        table.add_column(col, style="cyan" if col == "Query Summary" else "green")
    for _, row in df.iterrows():
        table.add_row(*[str(val) for val in row])
    console.print(table)
    
    console.print("\n[bold green][✓] Complete End-to-End Execution Pipeline Finished Successfully.[/bold green]")

if __name__ == "__main__":
    run_pipeline()