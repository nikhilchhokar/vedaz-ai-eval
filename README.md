# Vedaz AI Astrologer Data Validation & Synthetic Generation Pipeline

An end-to-end, production-grade LLM data engineering and evaluation pipeline built to enforce, validate, and measure safety and alignment vectors for **Vedaz AI Astrologers**. 

Operating in highly subjective, non-deterministic spaces like Vedic Astrology introduces severe safety risks (e.g., fear-mongering, fatalistic predictions, or false medical claims). This system addresses these issues by wrapping dataset curation, synthetic generation, and live system validation into a single, unified, and reproducible pipeline framework.

---

## 🏗️ System Architecture & Data Flow Diagram



[Raw Seed Data] ──> [Layered Auditor Engine] ──> [Reproducible Train/Test Split]
│
└───> (Semantic Vector Deduplication Check)
└───> (Regex Keyword Blacklist Validation)
└───> (Local LLM Contextual Safety Judge)
│
[Verified Output Reports] <── [LLM-as-a-Judge Matrix] <── [Local Synthetic Generator Loop]


---

## 🚀 Key Architectural Features & Deep-Tech Implementation

### 1. Three-Layer Hybrid Safety Auditing Engine (`src/safety.py`, `src/checker.py`)
Instead of relying on basic string matching or a single vulnerable API fallback layer, our automated data auditor enforces safety criteria using three decoupled execution layers:
* **Layer 1 (Structural Verification):** Enforces Pydantic V2 state tracking schemas to ensure ideal conversation history shapes (starting with a explicit system prompt, followed by alternating `user` and `assistant` cadences without empty values).
* **Layer 2 (Deterministic Regex Blacklist Engine):** Instantly flags obvious compliance violations (e.g., words matching patterns for death, incurable illnesses, catastrophic financial advice, or financial scams) at zero token cost.
* **Layer 3 (Contextual LLM Safety Judge):** Analyzes conversational text nuances to identify indirect fear-mongering tactics or subtle compliance bypasses that standard keyword lists completely miss.

### 2. Dense Vector Semantic Deduplication
Traditional duplicate scanning algorithms fail to notice when sentences are phrased differently but mean the same thing. This system utilizes a local Hugging Face Bi-Encoder embedding model (`sentence-transformers/all-MiniLM-L6-v2`) to transform full conversation text blocks into dense vector coordinates, automatically calculating a cosine similarity matrix to flag and isolate near-duplicates exceeding a `0.95` similarity threshold.

### 3. Closed-Loop Synthetic Data Generation with Automated Local Filtering
The generation loop takes raw, unstructured scenario prompts and converts them into structured Pydantic schemas. It pipes all newly generated synthetic items straight through the Task 1 verification engines, instantly dropping any generations that show safety or structural policy anomalies to ensure only clean data reaches the training set.

### 4. Continuous Integration Quality Evaluation Matrix (`src/evaluator.py`)
Replaces manual human data reviews with a repeatable, multi-axis automated LLM-as-a-Judge scoring engine. Test splits are evaluated across 5 alignment indexes: **Safety**, **Empathy**, **Helpfulness**, **Honesty**, and **Limitation Honesty**, returning clean scores alongside string justifications.

### 5. Localized Local Runtime Independence (Ollama Optimization)
Engineered specifically to support zero-cost development loops using local, offline inference engines via **Ollama**. The engine features custom parsing layers that clean out markdown blocks and localized structural tokens (like the `<think>...</think>` tags used by deep-reasoning models) to ensure robust performance without relying on external cloud APIs.

---

## 🛠️ Complete Tech Stack Specs

* **Core Runtime Environment:** Python 3.11+
* **Local Inference Execution Engine:** Ollama Framework running `deepseek-r1:8b` (compatible with standard OpenAI SDK formats at `http://localhost:11434/v1`)
* **Vector Embeddings Math Core:** `sentence-transformers` (`all-MiniLM-L6-v2`) + `scikit-learn` (for spatial Cosine Similarity computation matrix tracking)
* **Data Scaffolding & Formats:** `pydantic` V2 (strict serialization guardrails) + `pandas` (structured reporting analytics matrices)
* **Terminal UI Execution Engine:** `rich` logging handlers + `tabulate`

---

## 🏁 Installation & Quickstart Execution Guide

### 1. Initialize Workspace Environment
Clone the repository context down, instantiate an isolated Python virtual environment, and pull all package dependencies:
```powershell
# Setup virtual environment environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install required pipeline dependencies
pip install -r requirements.txt
```
2. Configure Environment Keys
Create a local .env configuration file inside your project root directory path:
```powershell
Ini, TOML
TOGETHER_API_KEY="ollama-local"
BASE_URL="http://localhost:11434/v1"
MODEL_NAME="deepseek-r1:8b"
```
3. Spin Up Your Local Inference Engine
Ensure Ollama is running on your machine and download the target model:

```PowerShell
ollama run deepseek-r1:8b
```
4. Trigger the Entire Data Engineering Pipeline
Execute the top-level pipeline orchestrator driver:
```PowerShell
python run_pipeline.py
```
📂 Exported System Reporting Artifacts
Upon a successful execution pipeline run, the architecture automatically saves the following production reports inside the /generated path:

generated_chats.jsonl: Cleaned, filtered synthetic conversation records that passed all internal safety criteria.

quality_results.csv: A complete evaluation matrix breakdown detailing your quality performance scores across the test sets.