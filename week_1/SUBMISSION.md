# SUBMISSION — Week 1: LLM APIs, API-Key Safety & Conversation State

## What I Built

A `ChatAgent` Python class that wraps the OpenRouter API into a complete, interactive terminal chatbot. It supports model selection, multi-turn conversation with memory, a rolling buffer to manage token costs, auto-compaction (summarising old history), streaming responses, and a set of slash commands for introspection and control.

The three files are:
- **`build1.py`** — A single-turn script that sends one prompt and inspects the raw response object.
- **`build2.py`** — A multi-turn chatbot that maintains conversation history across turns.
- **`chatbot.py`** — The full `ChatAgent` class (main submission) with all features.

---

## What I Learned

### 1. The API is Stateless — This Changes Everything

This was the single biggest insight of the week. Before this, I assumed the model "remembers" our conversation like a human would. It does not. Every API call starts from absolute zero. The model has no session, no cookies, no memory.

I proved this in `build1.py` (Test 3): I asked the model a question, then in a *separate* call asked "What did I just ask you?" The model had no idea. It said it was the first message.

**Why this matters**: This means the entire burden of "memory" falls on the developer. The `messages` list IS the memory. If you forget to append the assistant's reply, or if you wipe the list, the conversation breaks. This is why every AI chatbot — including ChatGPT — actually resends the full conversation with every single message you type.

### 2. Tokens Are the Currency of LLMs

Tokens aren't just an abstract concept — they're the actual unit of cost, latency, and context limits. By printing `response.usage` after every call, I watched the numbers grow:

- A simple "hi" costs ~10 prompt tokens
- The system prompt alone uses ~50 tokens
- After 10 turns of conversation, the prompt_tokens were already 500+
- Every token of history you send gets re-processed by the model every time

This made the concept of context windows very concrete. A model with a 8K context limit literally can't hold a long conversation unless you manage the history.

### 3. Roles Structure the Conversation

The three roles (`system`, `user`, `assistant`) aren't just labels — they fundamentally shape how the model interprets the conversation:

- **`system`**: The invisible director. The user never sees it, but it controls the model's personality, tone, and rules. I experimented with different system prompts and the difference was dramatic — from "pirate speak" to "concise technical answers."
- **`user`**: What the human says. The model treats this as the input to respond to.
- **`assistant`**: What the AI previously said. This is critical — if you don't record and resend the assistant's replies, the model loses track of its own previous answers.

### 4. API Keys Are a Real Security Risk

This seems obvious, but the assignment made me think about it seriously. If I paste `sk-or-v1-abc123...` into my Python file and push to GitHub, bots will find it within minutes. They actively scan public repos for API key patterns.

The `.env` + `.gitignore` pattern is simple but effective. `load_dotenv()` reads the file, `os.environ["KEY"]` accesses it, and `.gitignore` makes sure git never sees the `.env` file.

---

## How I Implemented It & Why I Made Each Decision

### Decision 1: OOP with a `ChatAgent` Class

**How**: I wrapped all state and behavior into a single Python class with `__init__`, `call_model`, `compact_history`, `reset`, and `run` methods.

**Why**: The alternative was loose functions with global variables (`messages = []` at the top of the file, `client` as a global, etc.). That works for a toy script, but breaks down quickly:
- What if you want two conversations running in parallel? Globals can't do that.
- What if you want different models for different chats? You'd need to pass `model` to every function.
- Encapsulation keeps state contained. `agent._messages` belongs to that agent and nothing else can accidentally corrupt it.

The constructor takes `model`, `system_prompt`, `max_turns`, `buffer_strategy`, and `stream` — so you can create multiple agents with completely different configurations.

### Decision 2: Model-Agnostic Design

**How**: The `model` parameter is just a string passed to the API. The `ChatAgent` doesn't have any model-specific logic. I also built a selection menu showing 5 free models, but any valid OpenRouter model ID works.

**Why**: The assignment required this, but it also makes engineering sense. Hardcoding a model creates tight coupling. What happens when `deepseek-v4-flash` gets deprecated? With a model parameter, I just change the string. The entire rest of the code is unchanged. This is the Open/Closed Principle in practice — open for extension (new models), closed for modification (no code changes needed).

### Decision 3: Rolling Buffer with Two Strategies

**How**: I count non-system messages, divide by 2 to get turn pairs. If `turn_pairs > max_turns`, I trigger the configured strategy:

- **`drop`**: Remove messages at index 1 and 2 (oldest user + assistant pair). Simple `list.pop()` operations.
- **`summarise`**: Take the oldest messages, send them to the LLM with a "summarise this conversation" prompt, and replace them with a single `[context]` system message containing the summary.

**Why I implemented both**:

I started with `drop` because it's simpler. But when I tested it, the experience was jarring — the model would suddenly "forget" things mid-conversation. If I told it my name in turn 1 and the buffer dropped turn 1, it no longer knew my name.

So I built `summarise`. This was a meta moment — using the LLM to manage the LLM. The model summarises its own conversation history into a paragraph that preserves key facts (names, decisions, preferences). The result is dramatically better coherence.

**Why `summarise` is the default**: The extra API call costs maybe 200 tokens, but it saves potentially thousands of tokens in subsequent calls (a 500-token summary replaces 2000 tokens of raw messages). More importantly, it preserves the *meaning* of the conversation, which is what users actually care about.

**Why I kept `drop` as an option**: Sometimes you just want simplicity. For rapid testing or conversations where old context doesn't matter, dropping is faster and free.

### Decision 4: Streaming Output

**How**: I set `stream=True` in the API call, which returns an iterator instead of a complete response. Each chunk contains a few tokens. I print each chunk immediately using `sys.stdout.write()` + `sys.stdout.flush()` (not `print()`, which adds newlines).

**Why**: The difference in user experience is massive. Without streaming, you type a question and stare at a blank screen for 2-5 seconds. With streaming, text starts appearing almost instantly. The total time might be similar, but the *perceived* wait is much shorter. This is why every major chat interface (ChatGPT, Claude, Gemini) uses streaming.

### Decision 5: `/reset` Command for Experiencing Context Loss

**How**: `self._messages = [self._system_message.copy()]` — one line that wipes everything except the system prompt.

**Why**: This isn't just a feature — it's a teaching tool. The assignment specifically says: *"deliberately wipe the history mid-conversation and observe the model's response. That moment of confusion is the lesson."*

When you tell the bot your name, chat for a while, then `/reset` and ask "what's my name?" — the model genuinely has no idea. It's not pretending. Its entire universe of knowledge about you was in the `messages` list, and you just erased it. That visceral feeling of "oh, it really forgot everything" cements the stateless API concept better than any textbook explanation.

### Decision 6: `/compact` Command for Manual Compaction

**How**: Takes the oldest messages (keeping the last 2 turn pairs intact), sends them to the LLM for summarisation, replaces them with a single context message.

**Why**: Auto-compaction happens when the buffer overflows, but sometimes you want to compact manually — maybe you see `/tokens` showing high usage and want to trim proactively. It also lets you observe the compaction process: how the summary captures key facts, how many messages get compressed, and how the model behaves afterwards.

### Decision 7: `/tokens` and `/history` for Transparency

**How**: `/tokens` prints `prompt_tokens`, `completion_tokens`, `total_tokens`, session total, buffer limit, and compaction count. `/history` prints the raw messages list with role emojis and truncated content.

**Why**: These make the invisible visible. You can literally watch token counts grow as you chat. You can see exactly what the model receives on each call. This transforms the chatbot from a black box into a learning tool. Understanding the internals is the whole point of building from scratch instead of using LangChain.

### Decision 8: No External Libraries Beyond OpenAI SDK

**How**: All terminal formatting uses ANSI escape codes (`\033[1;36m` for colors, `\033[0m` for reset). No `rich`, no `colorama` (beyond what pip already installed), no `prompt_toolkit`.

**Why**: The assignment explicitly says: *"You do not use any external library other than openai / openrouter sdk."* But beyond compliance, this forced me to understand what those libraries actually do under the hood. ANSI codes are the primitive that `rich` and `colorama` wrap. Working at this level builds understanding.

---

## What Surprised Me

1. **Completion tokens vary wildly for the same prompt.** The haiku test sometimes used 40 tokens, sometimes 4000+. The model's "thinking" before the answer can consume tokens invisibly (with reasoning models).

2. **Two consecutive `user` messages don't crash the API.** I expected an error, but the model just treated them as one continuous user input. The API is more forgiving than I assumed — but the output quality suffers.

3. **System prompts don't consume many tokens.** My ~50-word system prompt was only ~50 tokens. The real token cost comes from conversation history growing over time.

4. **Summarisation quality depends on the model.** The smaller/faster models produce decent summaries, but they occasionally miss details. A more robust production system might use a dedicated summarisation model.

---

## If I Had More Time

- **Persistent storage**: Save conversations to a JSON file so they survive script restarts.
- **Token-based buffer**: Instead of counting turn pairs, track actual token count and compact when approaching the model's context limit.
- **Multiple system prompts**: Let the user switch personalities mid-conversation.
- **Export**: Save conversation history as Markdown for review.

---

## Libraries Used

- `openai` — OpenAI Python SDK (works with OpenRouter via `base_url` override)
- `python-dotenv` — Reads `.env` file and loads variables into `os.environ`
- `os`, `sys` — Standard library only

No frameworks. No LangChain. No abstractions. Just the primitives.
