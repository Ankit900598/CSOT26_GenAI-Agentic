# CSOT26 GenAI-Agentic Track — Week 1

## LLM APIs, API-Key Safety & Conversation State

This project implements a multi-turn chatbot with proper API key management, conversation state handling, and a rolling buffer system.

---

## Quick Start

```bash
# 1. Install dependencies
pip install openai python-dotenv

# 2. Set up your API key
# Create a .env file with:
# OPENROUTER_API_KEY=sk-or-v1-your-key-here

# 3. Run Build 1 (single-turn test)
python build1.py

# 4. Run Build 2 (multi-turn chatbot)
python build2.py

# 5. Run the main submission
python chatbot.py
```

---

## Project Structure

| File | Description |
|---|---|
| `build1.py` | Build 1: Single-turn API call with response inspection |
| `build2.py` | Build 2: Multi-turn chatbot with conversation history |
| `chatbot.py` | **Main Submission**: ChatAgent class with full features |
| `SUBMISSION.md` | Design decisions and learnings |
| `.env` | API key (gitignored) |
| `.gitignore` | Protects .env from being committed |

---

## Features

- ✅ OOP ChatAgent class with configurable options
- ✅ Model-agnostic — choose from multiple free models
- ✅ Rolling buffer with two overflow strategies (drop / summarise)
- ✅ Streaming output (tokens appear live)
- ✅ Rich command system (`/help`, `/reset`, `/tokens`, `/compact`, `/history`)
- ✅ API key loaded from environment (never in source)
- ✅ Extensive educational comments explaining every concept
