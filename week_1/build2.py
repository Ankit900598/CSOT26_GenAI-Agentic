"""
===============================================================================
BUILD 2: Multi-Turn Terminal Chatbot
===============================================================================
CSOT26 GenAI-Agentic Track — Week 1

PURPOSE:
    Now we graduate from single-turn to MULTI-TURN conversation.
    The key insight: since the API is stateless, WE must maintain
    the conversation history and resend it with every call.

WHAT YOU'LL LEARN:
    1. How to maintain a `messages` list across turns
    2. Why you must append BOTH user AND assistant messages
    3. What happens when you wipe history mid-conversation (context loss)
    4. The three message roles in action: system, user, assistant

THE BIG IDEA:
    Imagine you have amnesia and can only remember things written on a notepad.
    Every time someone talks to you, you re-read the ENTIRE notepad first,
    then respond, then write down what was said. That's exactly how the
    messages list works.

COMMANDS:
    - Type anything → sends it as a message
    - 'exit' or 'quit' → ends the session
    - '/reset' → wipes history (feel context loss!)
    - '/tokens' → shows token usage from last API call
    - '/history' → shows the raw messages list (for learning)

HOW TO RUN:
    python build2.py
===============================================================================
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# ============================================================
# GLOBAL: Store the last response's usage info
# We use a simple dict so the /tokens command can access it
# ============================================================
last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def run_chatbot():
    """
    A terminal chatbot that holds a coherent multi-turn conversation.

    THE ARCHITECTURE:
    ┌─────────────────────────────────────────────┐
    │                messages list                 │
    │                                              │
    │  [system]  "You are a helpful assistant."    │
    │  [user]    "My name is Dave."                │
    │  [assistant] "Nice to meet you, Dave!"       │
    │  [user]    "What's my name?"                 │
    │  [assistant] "Your name is Dave."            │
    │  ...                                         │
    │                                              │
    │  ↓ Entire list sent with EVERY API call ↓    │
    └─────────────────────────────────────────────┘

    WHY RESEND EVERYTHING?
    The API is stateless. It has no session ID, no cookies,
    no memory. The ONLY way it knows the conversation is by
    reading the messages you send. Miss a message → it's like
    it never happened.
    """

    global last_usage

    # --------------------------------------------------------
    # INITIALIZE THE CONVERSATION
    # --------------------------------------------------------
    # The messages list starts with a SYSTEM message.
    #
    # SYSTEM messages:
    #   - Set the AI's personality, tone, and rules
    #   - Are invisible to the user (they don't see this)
    #   - Stay at position [0] throughout the conversation
    #   - Think of it as "instructions to the actor before the show"

    messages = [
        {
            "role": "system",
            "content": (
                "You are a friendly, helpful assistant with a warm personality. "
                "You remember everything the user tells you in this conversation. "
                "Be concise but thorough. If the user asks about previous messages, "
                "refer back to what was said earlier."
            ),
        }
    ]

    print("=" * 60)
    print("🤖 BUILD 2: Multi-Turn Terminal Chatbot")
    print("=" * 60)
    print("Chat started! I'll remember everything you tell me.")
    print()
    print("Commands:")
    print("  exit/quit  → End the session")
    print("  /reset     → Wipe history (experience context loss!)")
    print("  /tokens    → Show token usage from last call")
    print("  /history   → Show the raw messages list")
    print("=" * 60)
    print()

    while True:
        # --------------------------------------------------------
        # GET USER INPUT
        # --------------------------------------------------------
        try:
            user_input = input("\033[1;36m[YOU] \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        # Skip empty input
        if not user_input:
            continue

        # --------------------------------------------------------
        # HANDLE EXIT COMMANDS
        # --------------------------------------------------------
        if user_input.lower() in ("exit", "quit"):
            print("\nGoodbye! 👋")
            break

        # --------------------------------------------------------
        # HANDLE /reset COMMAND
        # --------------------------------------------------------
        # This deliberately wipes the conversation history.
        # The model will lose ALL context — it won't know your
        # name, what you discussed, anything.
        #
        # TRY THIS:
        #   1. Tell the bot your name
        #   2. Ask "what's my name?" (it will know!)
        #   3. Type /reset
        #   4. Ask "what's my name?" again (it won't know!)
        #
        # That moment of confusion IS the lesson. The model has
        # no inherent memory — it only knows what's in `messages`.

        if user_input == "/reset":
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a friendly, helpful assistant with a warm personality. "
                        "You remember everything the user tells you in this conversation."
                    ),
                }
            ]
            print("\n🔄 History wiped! The model has forgotten everything.")
            print("   Try asking it something about your previous conversation.\n")
            continue

        # --------------------------------------------------------
        # HANDLE /tokens COMMAND
        # --------------------------------------------------------
        # Shows token usage from the most recent API call.
        # This helps you understand the COST of conversation:
        #   - As history grows, prompt_tokens increase
        #   - Each turn adds both prompt AND completion tokens
        #   - Long conversations get expensive fast!

        if user_input == "/tokens":
            print(f"\n💰 Token usage from last API call:")
            print(f"   📤 Prompt tokens (your input + history): {last_usage['prompt_tokens']}")
            print(f"   📥 Completion tokens (AI's response):    {last_usage['completion_tokens']}")
            print(f"   📊 Total tokens:                         {last_usage['total_tokens']}")
            print(f"   📝 Messages in history:                  {len(messages)}\n")
            continue

        # --------------------------------------------------------
        # HANDLE /history COMMAND
        # --------------------------------------------------------
        # Shows the raw messages list so you can SEE the data structure.
        # This is the exact list sent to the API every call.

        if user_input == "/history":
            print(f"\n📋 Current messages list ({len(messages)} messages):")
            print("-" * 50)
            for i, msg in enumerate(messages):
                role_emoji = {"system": "⚙️", "user": "👤", "assistant": "🤖"}.get(
                    msg["role"], "❓"
                )
                # Truncate long messages for readability
                content = msg["content"]
                if len(content) > 80:
                    content = content[:77] + "..."
                print(f"  [{i}] {role_emoji} {msg['role']:>9}: {content}")
            print("-" * 50)
            print()
            continue

        # --------------------------------------------------------
        # STEP A: APPEND THE USER'S MESSAGE
        # --------------------------------------------------------
        # We add the user's input to the messages list.
        # The role is "user" — this tells the model "a human said this."

        messages.append({"role": "user", "content": user_input})

        # --------------------------------------------------------
        # STEP B: CALL THE API WITH FULL HISTORY
        # --------------------------------------------------------
        # We send the ENTIRE messages list — system message,
        # all previous user/assistant turns, AND the new user message.
        #
        # This is the key insight: the API needs the full context
        # every single time. It doesn't "remember" previous calls.

        try:
            response = client.chat.completions.create(
                model="moonshotai/kimi-k2.6:free",
                messages=messages,  # ← THE FULL HISTORY GOES HERE
            )

            # --------------------------------------------------------
            # STEP C: EXTRACT THE ASSISTANT'S REPLY
            # --------------------------------------------------------
            assistant_reply = response.choices[0].message.content

            # --------------------------------------------------------
            # STEP D: APPEND THE ASSISTANT'S REPLY TO HISTORY
            # --------------------------------------------------------
            # CRITICAL: We must also record what the ASSISTANT said!
            # If we skip this, the model won't know its own previous
            # responses in the next turn. The history would be broken:
            #   [user] "My name is Dave"
            #   [user] "What's my name?"  ← WHERE'S THE ASSISTANT TURN?
            #
            # The model expects alternating user/assistant turns after
            # the system message.

            messages.append({"role": "assistant", "content": assistant_reply})

            # Update token usage for /tokens command
            if response.usage:
                last_usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            # --------------------------------------------------------
            # STEP E: DISPLAY THE REPLY
            # --------------------------------------------------------
            print(f"\033[1;32m[MODEL]\033[0m {assistant_reply}\n")

        except Exception as e:
            # --------------------------------------------------------
            # ERROR HANDLING
            # --------------------------------------------------------
            # API calls can fail for many reasons:
            #   - Invalid API key
            #   - Rate limiting (too many requests)
            #   - Network issues
            #   - Model temporarily unavailable
            #
            # Always handle errors gracefully — don't crash!

            print(f"\n❌ API Error: {e}")
            print("   (Removing last user message from history)\n")
            # Remove the user message we just added since the call failed
            messages.pop()


if __name__ == "__main__":
    run_chatbot()
