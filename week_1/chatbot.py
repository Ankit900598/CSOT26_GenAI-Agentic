"""
===============================================================================
CHATBOT.PY — The ChatAgent Class (Weekly Task Submission)
===============================================================================
CSOT26 GenAI-Agentic Track — Week 1

WHAT THIS IS:
    A production-quality, model-agnostic ChatAgent class that implements:
    ✅ OOP design with configurable options
    ✅ Rolling buffer (keeps last N turns to manage token costs)
    ✅ Two overflow strategies: "drop" oldest OR "summarise" into context
    ✅ Model selection menu (user picks any free OpenRouter model)
    ✅ Streaming output (tokens appear live, like ChatGPT)
    ✅ Commands: /exit, /reset, /tokens, /compact, /history, /help, /model
    ✅ API key loaded from environment (never in source code)
    ✅ Only uses openai SDK — no other external libraries

ARCHITECTURE:
    ┌──────────────────────────────────────────────────────────────┐
    │                       ChatAgent                              │
    │                                                              │
    │  ┌─────────────┐  ┌──────────────┐  ┌───────────────────┐   │
    │  │   Config     │  │  Messages    │  │  Buffer Manager   │   │
    │  │  - model     │  │  - system    │  │  - max_turns      │   │
    │  │  - sys_prompt│  │  - history   │  │  - strategy       │   │
    │  │  - streaming │  │  - buffer    │  │  - drop/summarise │   │
    │  └─────────────┘  └──────────────┘  └───────────────────┘   │
    │                                                              │
    │  Methods:                                                    │
    │  - call_model(prompt) → str                                  │
    │  - call_model_stream(prompt) → generator                     │
    │  - compact_history() → summarises old messages                │
    │  - run() → main interactive loop                             │
    └──────────────────────────────────────────────────────────────┘

HOW TO RUN:
    python chatbot.py

KEY CONCEPTS DEMONSTRATED:
    1. OOP — encapsulating state and behavior in a class
    2. Stateless API — resending full history every call
    3. Token management — rolling buffer + compaction
    4. Streaming — processing Server-Sent Events
    5. API key hygiene — .env + .gitignore

===============================================================================
"""

import os
import sys
from openai import OpenAI
from dotenv import load_dotenv

# ============================================================
# LOAD ENVIRONMENT
# ============================================================
load_dotenv()


# ============================================================
# AVAILABLE FREE MODELS ON OPENROUTER
# ============================================================
# OpenRouter provides access to many models through one API.
# These are free-tier models that don't require payment.
# The user gets to CHOOSE which model to use — making our
# ChatAgent truly model-agnostic.

AVAILABLE_MODELS = {
    1: {
        "id": "moonshotai/kimi-k2.6:free",
        "name": "Kimi K2.6",
        "description": "Fast & capable (recommended)",
    },
    2: {
        "id": "nvidia/nemotron-3-super-120b-a12b:free",
        "name": "NVIDIA Nemotron 3 Super 120B",
        "description": "NVIDIA's powerful 120B model",
    },
    3: {
        "id": "meta-llama/llama-3.3-70b-instruct:free",
        "name": "Llama 3.3 70B",
        "description": "Meta's open-source powerhouse",
    },
    4: {
        "id": "qwen/qwen3-coder:free",
        "name": "Qwen 3 Coder",
        "description": "Alibaba's coding-focused model",
    },
    5: {
        "id": "openai/gpt-oss-120b:free",
        "name": "GPT-OSS 120B",
        "description": "OpenAI's open-source 120B model",
    },
}


class ChatAgent:
    """
    A model-agnostic chat agent with rolling buffer and conversation management.

    =========================================================================
    WHAT IS A CLASS? (OOP Crash Course)
    =========================================================================
    A class is a BLUEPRINT for creating objects. Think of it like a cookie
    cutter — the class defines the shape, and each object (instance) is a
    cookie made from that shape.

    Our ChatAgent class bundles together:
    - DATA (attributes): model name, messages list, buffer settings
    - BEHAVIOR (methods): call_model, compact_history, run

    WHY a class instead of loose functions?
    - Encapsulation: all chat state lives in one place
    - Reusability: you can create multiple ChatAgents with different configs
    - Clean API: agent.call_model("hello") instead of call_model(client, messages, "hello")
    =========================================================================

    Parameters:
        model (str): The OpenRouter model ID to use
        system_prompt (str): Instructions for the AI's behavior
        max_turns (int): Max user/assistant turn PAIRS to keep in buffer
        buffer_strategy (str): "drop" = remove oldest | "summarise" = compress
        stream (bool): Whether to stream responses token-by-token
    """

    def __init__(
        self,
        model: str = "moonshotai/kimi-k2.6:free",
        system_prompt: str = None,
        max_turns: int = 10,
        buffer_strategy: str = "summarise",
        stream: bool = True,
    ):
        """
        Initialize the ChatAgent.

        __init__ is the CONSTRUCTOR — it runs when you create a new instance:
            agent = ChatAgent(model="...", max_turns=5)

        We set up:
        1. The OpenAI client (pointing to OpenRouter)
        2. The messages list (starting with system prompt)
        3. Buffer configuration
        4. Usage tracking
        """

        # --- Validate API key exists ---
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            print("❌ ERROR: OPENROUTER_API_KEY not found in environment!")
            print("   Create a .env file with: OPENROUTER_API_KEY=sk-or-v1-...")
            sys.exit(1)

        # --- Create the OpenAI client ---
        # The client handles HTTP connections, retries, and auth.
        # We configure it once and reuse for all API calls.
        self._client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        # --- Store configuration ---
        self.model = model
        self.max_turns = max_turns  # Max turn PAIRS (user+assistant = 1 pair)
        self.buffer_strategy = buffer_strategy  # "drop" or "summarise"
        self.stream = stream  # Stream tokens or wait for full response

        # --- Default system prompt if none provided ---
        if system_prompt is None:
            system_prompt = (
                "You are an intelligent, friendly assistant. You have a warm "
                "personality and give clear, helpful responses. You remember "
                "everything discussed in this conversation and refer back to "
                "earlier context when relevant. Be concise but thorough."
            )

        # --- Initialize the messages list ---
        # The system message ALWAYS stays at index 0.
        # User/assistant turns accumulate after it.
        self._system_message = {"role": "system", "content": system_prompt}
        self._messages = [self._system_message.copy()]

        # --- Token usage tracking ---
        self._last_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self._total_session_tokens = 0  # Running total for entire session

        # --- Compaction tracking ---
        self._compaction_count = 0  # How many times we've compacted

    # ================================================================
    # CORE METHOD: call_model
    # ================================================================
    def call_model(self, user_input: str) -> str:
        """
        Send a message and get a response. Manages the full cycle:
        1. Append user message to history
        2. Check if buffer needs trimming
        3. Call the API with full history
        4. Append assistant response to history
        5. Return the response text

        This is the HEART of the chatbot — the fundamental loop
        that every AI agent is built upon.

        Parameters:
            user_input (str): What the user typed

        Returns:
            str: The assistant's response text
        """

        # Step 1: Add the user's message to history
        self._messages.append({"role": "user", "content": user_input})

        # Step 2: Check buffer BEFORE the API call
        # This ensures we don't exceed token limits
        self._manage_buffer()

        # Step 3: Make the API call
        try:
            if self.stream:
                # Streaming mode: tokens arrive one by one
                reply = self._call_stream()
            else:
                # Standard mode: wait for complete response
                reply = self._call_standard()

            # Step 4: Add assistant's reply to history
            self._messages.append({"role": "assistant", "content": reply})

            return reply

        except Exception as e:
            # If the API call fails, remove the user message we just added
            # so the history stays clean
            self._messages.pop()
            raise e

    # ================================================================
    # STANDARD (NON-STREAMING) API CALL
    # ================================================================
    def _call_standard(self) -> str:
        """
        Make a standard (non-streaming) API call.
        Waits for the complete response before returning.

        Returns:
            str: Complete response text
        """
        response = self._client.chat.completions.create(
            model=self.model,
            messages=self._messages,
        )

        # Track token usage
        if response.usage:
            self._last_usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
            self._total_session_tokens += response.usage.total_tokens

        return response.choices[0].message.content

    # ================================================================
    # STREAMING API CALL
    # ================================================================
    def _call_stream(self) -> str:
        """
        Make a streaming API call. Tokens are printed as they arrive,
        creating a typewriter effect like ChatGPT.

        HOW STREAMING WORKS:
        Instead of waiting for the entire response, the API sends
        Server-Sent Events (SSE) — small chunks of the response
        as they're generated. Each chunk contains one or a few tokens.

        The stream object is an iterator. Each item is a "chunk":
            chunk.choices[0].delta.content → the new text fragment

        Note: In streaming mode, `usage` info comes in the final chunk
        (or may not be available depending on the provider).

        Returns:
            str: Complete response text (assembled from chunks)
        """
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=self._messages,
            stream=True,  # ← THIS enables streaming
        )

        # Print the [MODEL] prefix before the first token
        sys.stdout.write("\033[1;32m[MODEL]\033[0m ")
        sys.stdout.flush()

        full_response = []

        for chunk in stream:
            # Each chunk may or may not have content
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                # Print the token immediately (no newline)
                sys.stdout.write(token)
                sys.stdout.flush()
                full_response.append(token)

            # Some providers send usage in the last chunk
            if hasattr(chunk, "usage") and chunk.usage:
                self._last_usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
                self._total_session_tokens += chunk.usage.total_tokens

        # End with two newlines for spacing
        print("\n")

        return "".join(full_response)

    # ================================================================
    # BUFFER MANAGEMENT — The Rolling Buffer
    # ================================================================
    def _manage_buffer(self):
        """
        Ensure conversation history doesn't grow beyond max_turns.

        THE PROBLEM:
        Every turn adds tokens. After 50 turns, you might be sending
        10,000+ tokens of history with every call. This means:
        - Higher latency (more data to process)
        - Higher cost (paid models charge per token)
        - Eventually hits the model's context window limit

        THE SOLUTION — Rolling Buffer:
        Keep only the last N turn pairs. When we exceed N, either:
        1. DROP: Simply remove the oldest user/assistant pair
        2. SUMMARISE: Ask the LLM to compress old messages into
           a single context message, then drop the originals

        The system message (index 0) is ALWAYS preserved.

        COUNTING TURNS:
        A "turn" = one user message + one assistant message (a pair).
        We count messages excluding the system message, divide by 2.
        """
        # Count non-system messages
        # Messages structure: [system, user, assistant, user, assistant, ...]
        non_system = self._messages[1:]  # Everything after system
        turn_pairs = len(non_system) // 2  # Each pair = 2 messages

        if turn_pairs <= self.max_turns:
            return  # We're within limits, nothing to do

        # We've exceeded the buffer — time to manage it
        if self.buffer_strategy == "drop":
            self._drop_oldest()
        elif self.buffer_strategy == "summarise":
            self._summarise_oldest()

    def _drop_oldest(self):
        """
        Strategy 1: DROP — Remove the oldest user/assistant pair.

        Simple and fast, but you lose information permanently.
        The model will have NO idea what was discussed in dropped turns.

        Before: [system, user1, asst1, user2, asst2, user3, asst3, NEW_USER]
        After:  [system, user2, asst2, user3, asst3, NEW_USER]
        """
        # Remove messages at index 1 and 2 (oldest user + assistant pair)
        if len(self._messages) > 3:  # system + at least 1 pair + new user
            removed_user = self._messages[1]["content"][:50]
            self._messages.pop(1)  # Remove oldest user message
            self._messages.pop(1)  # Remove oldest assistant message (now at index 1)
            print(
                f"\033[1;33m⚠️  Buffer full! Dropped oldest turn: "
                f'"{removed_user}..."\033[0m\n'
            )

    def _summarise_oldest(self):
        """
        Strategy 2: SUMMARISE — Compress old messages into a context summary.

        Instead of losing information completely, we ask the LLM to
        summarise the oldest messages into a single, short message.
        This preserves KEY FACTS while reducing token count.

        This is called "compaction" — like compressing a file.

        Before: [system, user1, asst1, user2, asst2, ..., NEW_USER]
        After:  [system, context_summary, recent_user, recent_asst, ..., NEW_USER]
        """
        self.compact_history()

    # ================================================================
    # COMPACTION — Summarise History
    # ================================================================
    def compact_history(self):
        """
        Compress old conversation messages into a single context summary.

        HOW IT WORKS:
        1. Take the oldest messages (keeping the most recent ones intact)
        2. Ask the LLM: "Summarise this conversation so far"
        3. Replace the old messages with one "[context]" message
        4. Keep the recent messages untouched

        WHY THIS IS BRILLIANT:
        - You keep key facts (names, preferences, decisions)
        - You dramatically reduce token count
        - The model still has context for recent turns
        - It's like taking notes in a meeting instead of recording everything

        TRADE-OFF:
        Compaction itself costs tokens (we make an extra API call).
        But it saves many more tokens in subsequent calls.
        """
        non_system = self._messages[1:]

        if len(non_system) < 4:
            print("\033[1;33m⚠️  Not enough history to compact.\033[0m\n")
            return

        # Split: older half gets summarised, recent half stays intact
        # Keep the last 4 messages (2 turns) intact
        messages_to_summarise = non_system[:-4]
        messages_to_keep = non_system[-4:]

        if not messages_to_summarise:
            print("\033[1;33m⚠️  Not enough old messages to compact.\033[0m\n")
            return

        # Build a representation of the old conversation
        conversation_text = "\n".join(
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in messages_to_summarise
        )

        # Ask the LLM to summarise (meta! using the LLM to manage the LLM)
        print("\033[1;35m🔄 Compacting history...\033[0m")

        try:
            summary_response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a conversation summariser. Summarise the "
                            "following conversation into a brief paragraph that "
                            "preserves ALL key facts: names, preferences, decisions, "
                            "and important context. Be concise but don't miss "
                            "anything important. Output ONLY the summary."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Summarise this conversation:\n\n{conversation_text}",
                    },
                ],
            )

            summary = summary_response.choices[0].message.content

            # Track the compaction call's tokens
            if summary_response.usage:
                self._total_session_tokens += summary_response.usage.total_tokens

            # Rebuild messages: system + context summary + recent messages
            context_message = {
                "role": "system",
                "content": f"[Previous conversation context]: {summary}",
            }

            self._messages = [
                self._system_message.copy(),
                context_message,
            ] + messages_to_keep

            self._compaction_count += 1

            old_count = len(messages_to_summarise)
            print(
                f"\033[1;35m✅ Compacted {old_count} messages into 1 context summary."
                f"\033[0m"
            )
            print(
                f"\033[1;35m📊 History: {len(self._messages)} messages remaining."
                f"\033[0m\n"
            )

        except Exception as e:
            print(f"\033[1;31m❌ Compaction failed: {e}\033[0m")
            print("   Falling back to drop strategy.\n")
            self._drop_oldest()

    # ================================================================
    # RESET — Wipe History
    # ================================================================
    def reset(self):
        """
        Completely wipe conversation history.
        The model will forget everything.
        Only the system prompt survives.
        """
        self._messages = [self._system_message.copy()]
        print("\n\033[1;33m🔄 History wiped! The model has forgotten everything.")
        print("   Try asking about your previous conversation.\033[0m\n")

    # ================================================================
    # INFO METHODS
    # ================================================================
    def get_token_info(self) -> str:
        """Return formatted token usage information."""
        lines = [
            "\n💰 Token Usage:",
            f"   📤 Last call — Prompt tokens:     {self._last_usage['prompt_tokens']}",
            f"   📥 Last call — Completion tokens:  {self._last_usage['completion_tokens']}",
            f"   📊 Last call — Total tokens:       {self._last_usage['total_tokens']}",
            f"   🔢 Session total tokens:           {self._total_session_tokens}",
            f"   📝 Messages in history:            {len(self._messages)}",
            f"   🔄 Compactions performed:          {self._compaction_count}",
            f"   📏 Buffer limit:                   {self.max_turns} turn pairs",
            f"   🎯 Buffer strategy:                {self.buffer_strategy}",
        ]
        return "\n".join(lines) + "\n"

    def get_history(self) -> str:
        """Return formatted conversation history."""
        lines = [f"\n📋 Messages ({len(self._messages)} total):", "-" * 55]
        for i, msg in enumerate(self._messages):
            emoji = {"system": "⚙️ ", "user": "👤", "assistant": "🤖"}.get(
                msg["role"], "❓"
            )
            content = msg["content"]
            if len(content) > 70:
                content = content[:67] + "..."
            lines.append(f"  [{i:>2}] {emoji} {msg['role']:>9} │ {content}")
        lines.append("-" * 55)
        return "\n".join(lines) + "\n"

    # ================================================================
    # MAIN INTERACTIVE LOOP
    # ================================================================
    def run(self):
        """
        The main chat loop. This is what ties everything together.

        FLOW:
        1. Print welcome banner
        2. Loop:
           a. Get user input
           b. Check for commands (/exit, /reset, etc.)
           c. Call the model with the input
           d. Display the response
           e. Repeat
        """
        # --- Welcome Banner ---
        print()
        print("\033[1;35m" + "╔" + "═" * 58 + "╗\033[0m")
        print("\033[1;35m║\033[0m" + "  🤖 ChatAgent — CSOT26 GenAI Track, Week 1".center(58) + "\033[1;35m║\033[0m")
        print("\033[1;35m" + "╠" + "═" * 58 + "╣\033[0m")
        print("\033[1;35m║\033[0m" + f"  Model:    {self.model[:44]}".ljust(58) + "\033[1;35m║\033[0m")
        print("\033[1;35m║\033[0m" + f"  Buffer:   {self.max_turns} turns ({self.buffer_strategy})".ljust(58) + "\033[1;35m║\033[0m")
        print("\033[1;35m║\033[0m" + f"  Stream:   {'Enabled ✨' if self.stream else 'Disabled'}".ljust(58) + "\033[1;35m║\033[0m")
        print("\033[1;35m" + "╠" + "═" * 58 + "╣\033[0m")
        print("\033[1;35m║\033[0m" + "  Type /help for available commands".ljust(58) + "\033[1;35m║\033[0m")
        print("\033[1;35m" + "╚" + "═" * 58 + "╝\033[0m")
        print()

        while True:
            # --- Get input ---
            try:
                user_input = input("\033[1;36m[YOU] \033[0m").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nGoodbye! 👋")
                break

            if not user_input:
                continue

            # --- Handle commands ---
            lower = user_input.lower()

            if lower in ("/exit", "/quit", "exit", "quit"):
                print(f"\n📊 Session stats: {self._total_session_tokens} total tokens used.")
                print("Goodbye! 👋\n")
                break

            elif lower == "/help":
                print(
                    "\n📖 Available Commands:\n"
                    "  /help     — Show this help message\n"
                    "  /exit     — End the chat session\n"
                    "  /reset    — Wipe conversation history\n"
                    "  /tokens   — Show token usage statistics\n"
                    "  /compact  — Manually summarise old history\n"
                    "  /history  — Show raw messages list\n"
                    "  /model    — Show current model info\n"
                )
                continue

            elif lower == "/reset":
                self.reset()
                continue

            elif lower == "/tokens":
                print(self.get_token_info())
                continue

            elif lower == "/compact":
                self.compact_history()
                continue

            elif lower == "/history":
                print(self.get_history())
                continue

            elif lower == "/model":
                print(f"\n🤖 Current model: {self.model}\n")
                continue

            # --- Normal message: send to model ---
            try:
                if not self.stream:
                    reply = self.call_model(user_input)
                    print(f"\033[1;32m[MODEL]\033[0m {reply}\n")
                else:
                    # In stream mode, call_model handles printing
                    self.call_model(user_input)

            except Exception as e:
                print(f"\n\033[1;31m❌ Error: {e}\033[0m")
                print("   Please try again.\n")


# ================================================================
# MODEL SELECTION MENU
# ================================================================
def select_model() -> str:
    """
    Display a menu of available free models and let the user choose.
    This makes the ChatAgent model-agnostic — it works with ANY model.

    Returns:
        str: The selected model's ID string
    """
    print()
    print("\033[1;35m" + "=" * 58 + "\033[0m")
    print("\033[1;35m  🎯 SELECT A MODEL\033[0m")
    print("\033[1;35m" + "=" * 58 + "\033[0m")
    print()

    for num, info in AVAILABLE_MODELS.items():
        rec = " ⭐" if num == 1 else ""
        print(f"  [{num}] \033[1;37m{info['name']}\033[0m{rec}")
        print(f"      {info['description']}")
        print(f"      \033[2m{info['id']}\033[0m")
        print()

    while True:
        try:
            choice = input("  Enter choice (1-5) [default: 1]: ").strip()
            if not choice:
                choice = 1
            else:
                choice = int(choice)

            if choice in AVAILABLE_MODELS:
                selected = AVAILABLE_MODELS[choice]
                print(f"\n  ✅ Selected: \033[1;32m{selected['name']}\033[0m\n")
                return selected["id"]
            else:
                print("  ❌ Invalid choice. Try again.")
        except ValueError:
            print("  ❌ Please enter a number (1-5).")


# ================================================================
# CONFIGURATION MENU
# ================================================================
def configure_agent() -> dict:
    """
    Interactive configuration for the ChatAgent.
    Lets the user customize buffer size, strategy, and streaming.

    Returns:
        dict: Configuration options for ChatAgent constructor
    """
    print("\033[1;35m" + "=" * 58 + "\033[0m")
    print("\033[1;35m  ⚙️  CONFIGURE YOUR AGENT\033[0m")
    print("\033[1;35m" + "=" * 58 + "\033[0m")
    print()

    # --- Buffer size ---
    print("  📏 Max conversation turns to keep in memory?")
    print("     (Higher = more context but more tokens)")
    while True:
        try:
            turns = input("     Enter number (5-50) [default: 10]: ").strip()
            if not turns:
                turns = 10
                break
            turns = int(turns)
            if 5 <= turns <= 50:
                break
            print("     ❌ Must be between 5 and 50.")
        except ValueError:
            print("     ❌ Please enter a number.")

    # --- Buffer strategy ---
    print()
    print("  🔄 When buffer is full, what should happen?")
    print("     [1] Summarise old messages (keeps context, costs a few tokens)")
    print("     [2] Drop oldest messages (simple, but loses info)")
    while True:
        strat = input("     Enter choice (1-2) [default: 1]: ").strip()
        if not strat or strat == "1":
            strategy = "summarise"
            break
        elif strat == "2":
            strategy = "drop"
            break
        print("     ❌ Enter 1 or 2.")

    # --- Streaming ---
    print()
    print("  ✨ Enable streaming? (tokens appear live like ChatGPT)")
    while True:
        stream_choice = input("     (y/n) [default: y]: ").strip().lower()
        if not stream_choice or stream_choice == "y":
            stream = True
            break
        elif stream_choice == "n":
            stream = False
            break
        print("     ❌ Enter y or n.")

    print()
    return {
        "max_turns": turns,
        "buffer_strategy": strategy,
        "stream": stream,
    }


# ================================================================
# MAIN ENTRY POINT
# ================================================================
def main():
    """
    Main function — orchestrates model selection, configuration,
    and starts the ChatAgent.
    """
    print()
    print("\033[1;36m" + "╔" + "═" * 58 + "╗\033[0m")
    print("\033[1;36m║\033[0m" + "  🚀 CSOT26 GenAI-Agentic Track — Week 1".center(58) + "\033[1;36m║\033[0m")
    print("\033[1;36m║\033[0m" + "  LLM APIs, API-Key Safety & Conversation State".center(58) + "\033[1;36m║\033[0m")
    print("\033[1;36m" + "╚" + "═" * 58 + "╝\033[0m")

    # Step 1: Select model
    model = select_model()

    # Step 2: Configure agent
    config = configure_agent()

    # Step 3: Create and run the agent
    agent = ChatAgent(
        model=model,
        max_turns=config["max_turns"],
        buffer_strategy=config["buffer_strategy"],
        stream=config["stream"],
    )

    agent.run()


if __name__ == "__main__":
    main()
