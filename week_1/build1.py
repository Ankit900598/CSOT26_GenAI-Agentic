"""
===============================================================================
BUILD 1: Single-Turn LLM API Call
===============================================================================
CSOT26 GenAI-Agentic Track — Week 1

PURPOSE:
    This is your FIRST ever LLM API call. We send ONE prompt, get ONE response.
    Think of it like ordering one dish at a restaurant — no conversation, just
    a single request-response cycle.

WHAT YOU'LL LEARN:
    1. How to set up the OpenAI client (pointing at OpenRouter)
    2. What `chat.completions.create` actually returns
    3. How to extract the assistant's text from the response
    4. What tokens are and how usage is tracked
    5. Why API keys must NEVER be in source code

KEY CONCEPT — The Stateless API:
    Every API call is independent. The model has ZERO memory of previous calls.
    If you call it twice, the second call has no idea the first one happened.
    This is why later (in Build 2) we'll need to manually send conversation history.

HOW TO RUN:
    1. Make sure your .env file has OPENROUTER_API_KEY set
    2. Run: python build1.py
===============================================================================
"""

# ============================================================
# STEP 1: IMPORTS
# ============================================================
# We need exactly 3 things:
#   - os: to read environment variables
#   - OpenAI: the SDK client (works with OpenRouter too!)
#   - load_dotenv: reads .env file and loads it into os.environ

import os
from openai import OpenAI
from dotenv import load_dotenv

# ============================================================
# STEP 2: LOAD THE API KEY SAFELY
# ============================================================
# load_dotenv() reads the .env file in the current directory
# and loads each KEY=VALUE pair into the environment.
#
# WHY NOT just paste the key here?
#   - If you commit this file to git, the key is leaked FOREVER
#   - Anyone who sees your code gets free access to your account
#   - Bots actively scan GitHub for leaked API keys
#
# RULE: Key in .env → .env in .gitignore → ALWAYS

load_dotenv()

# ============================================================
# STEP 3: CREATE THE CLIENT
# ============================================================
# The OpenAI Python SDK works with ANY OpenAI-compatible API.
# We just change the base_url to point to OpenRouter instead.
#
# Think of the client as your "connection" to the restaurant kitchen.
# You create it once and use it for all your orders.

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",    # OpenRouter's endpoint
    api_key=os.environ["OPENROUTER_API_KEY"],    # Key from .env file
)


def call_model(prompt: str) -> str:
    """
    Make a single chat completion call and return the assistant's response.

    WHAT HAPPENS UNDER THE HOOD:
    1. Your prompt gets tokenized (split into subword pieces)
       Example: "What is AI?" → ["What", " is", " AI", "?"] (4 tokens)
    2. These tokens are sent to the model as an HTTP POST request
    3. The model generates response tokens one by one (autoregressive)
    4. The complete response is packaged and sent back to you

    THE MESSAGES LIST:
    The API expects a list of message objects, each with:
      - "role": who said it ("system", "user", or "assistant")
      - "content": what they said (the actual text)

    For a single-turn call, we just need one "user" message.
    We also add a "system" message to set the AI's personality/behavior.

    Parameters:
        prompt (str): The user's question or instruction

    Returns:
        str: The assistant's text response
    """

    # --------------------------------------------------------
    # THE API CALL
    # --------------------------------------------------------
    # chat.completions.create() is THE fundamental LLM operation.
    # Everything in AI engineering — agents, RAG, chains — is
    # built on top of this single function call.

    response = client.chat.completions.create(
        model="moonshotai/kimi-k2.6:free",  # Free model on OpenRouter
        messages=[
            # SYSTEM MESSAGE: Sets the AI's behavior/personality
            # This is like giving the chef special instructions
            # before they start cooking. The AI follows these
            # guidelines for the entire conversation.
            {
                "role": "system",
                "content": (
                    "You are a helpful, concise assistant. "
                    "Answer questions clearly and directly. "
                    "If you don't know something, say so honestly."
                ),
            },
            # USER MESSAGE: The actual prompt/question
            # This is your "order" — what you want the AI to do
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    # --------------------------------------------------------
    # INSPECTING THE RESPONSE OBJECT
    # --------------------------------------------------------
    # The response contains MUCH more than just the text.
    # Let's explore everything inside it:

    print("\n" + "=" * 60)
    print("🔍 FULL RESPONSE OBJECT (for learning):")
    print("=" * 60)

    # The raw response object — look at ALL the fields!
    print(f"\n📦 Response type: {type(response).__name__}")
    print(f"📋 Response ID: {response.id}")
    print(f"🤖 Model used: {response.model}")
    print(f"📅 Created at: {response.created}")

    # --------------------------------------------------------
    # UNDERSTANDING response.choices
    # --------------------------------------------------------
    # `choices` is a LIST because the API *can* return multiple
    # alternative responses (if you set n>1). Usually it's just one.
    # Each choice has:
    #   - index: which alternative this is (0, 1, 2...)
    #   - message: the actual response (with role + content)
    #   - finish_reason: WHY the model stopped generating
    #       "stop" = natural ending
    #       "length" = hit max token limit
    #       "content_filter" = blocked by safety filter

    print(f"\n📝 Number of choices: {len(response.choices)}")
    print(f"🏁 Finish reason: {response.choices[0].finish_reason}")
    print(f"👤 Response role: {response.choices[0].message.role}")

    # --------------------------------------------------------
    # UNDERSTANDING response.usage
    # --------------------------------------------------------
    # Token usage is CRITICAL to understand:
    #   - prompt_tokens: how many tokens YOUR input used
    #   - completion_tokens: how many tokens the AI generated
    #   - total_tokens: sum of both
    #
    # WHY THIS MATTERS:
    #   - Paid models charge per token
    #   - Models have a max context length (e.g., 8K, 128K tokens)
    #   - More history = more prompt tokens = higher cost & latency

    if response.usage:
        print(f"\n💰 TOKEN USAGE:")
        print(f"   📤 Prompt tokens (your input):     {response.usage.prompt_tokens}")
        print(f"   📥 Completion tokens (AI output):   {response.usage.completion_tokens}")
        print(f"   📊 Total tokens:                    {response.usage.total_tokens}")

    print("=" * 60)

    # --------------------------------------------------------
    # EXTRACT AND RETURN THE TEXT
    # --------------------------------------------------------
    # The actual text is nested inside:
    #   response.choices[0].message.content
    #
    # Breaking it down:
    #   response          → the full API response
    #   .choices          → list of generated alternatives
    #   [0]               → first (usually only) alternative
    #   .message          → the message object
    #   .content          → the actual text string

    return response.choices[0].message.content


# ============================================================
# STEP 4: RUN IT!
# ============================================================
if __name__ == "__main__":
    print("🚀 BUILD 1: Single-Turn LLM API Call")
    print("=" * 60)

    # --- Test 1: Basic question ---
    print("\n📌 Test 1: Basic factual question")
    print("-" * 40)
    answer = call_model("What is the capital of Australia?")
    print(f"\n✅ Assistant's answer: {answer}")

    # --- Test 2: Creative prompt ---
    print("\n\n📌 Test 2: Creative prompt")
    print("-" * 40)
    answer = call_model("Write a haiku about programming.")
    print(f"\n✅ Assistant's answer: {answer}")

    # --- Test 3: Demonstrating statelessness ---
    print("\n\n📌 Test 3: Proving the API is stateless")
    print("-" * 40)
    print("(Watch: the model won't remember Test 1's answer)")
    answer = call_model("What question did I just ask you?")
    print(f"\n✅ Assistant's answer: {answer}")
    print("\n💡 LESSON: The model says it doesn't know! Each call is")
    print("   a clean slate. This is why we need conversation state")
    print("   management (Build 2).")
