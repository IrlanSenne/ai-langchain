# =============================================================================
# disccount.py — A simple agent built "by hand" with LangChain
#
# THE BIG IDEA
# ------------
# An LLM (large language model) on its own can only generate text. It does
# not know the real price of a product, and it is bad at math. So we give it
# TOOLS: regular Python functions that it can "ask" us to run.
#
# The flow is a LOOP (the famous "agent loop" / ReAct pattern):
#
#   1. We send the conversation to the LLM.
#   2. The LLM answers in one of two ways:
#        a) "I want to call tool X with arguments Y"  -> tool call
#        b) Plain text                                -> final answer
#   3. If (a): WE run the Python function, take the result and put it
#      back into the conversation. Go back to step 1.
#   4. If (b): we are done, we have the answer.
#
# Key point: the LLM NEVER runs code. It only returns a structured request
# (tool name + arguments). Our code is what actually runs the function.
# =============================================================================

# --- Imports -----------------------------------------------------------------

# Reads the .env file and puts its variables (e.g. LangSmith API keys) into
# os.environ, so the libraries can find them on their own.
from dotenv import load_dotenv

# "Factory" function that creates a chat model from any provider, based on a
# string like "ollama:qwen3:4b-instruct" or "openai:gpt-4o".
from langchain.chat_models import init_chat_model

# Decorator that turns a regular Python function into a LangChain Tool.
from langchain.tools import tool

# Message types that make up the conversation sent to the LLM:
#   SystemMessage -> behavior instructions ("who you are, the rules")
#   HumanMessage  -> what the user asked
#   AIMessage     -> what the LLM answered (returned by .invoke, not imported)
#   ToolMessage   -> the result of a tool we ran
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# LangSmith decorator: records (traces) everything that happens inside the
# decorated function, so you can see each step in the LangSmith dashboard.
from langsmith import traceable

# Load .env right at the start, before anything needs those variables.
load_dotenv()

# --- Settings ----------------------------------------------------------------

# Name of the local model in Ollama (you need to have run
# `ollama pull qwen3:4b-instruct`).
MODEL = "qwen3:4b-instruct"

# Safety limit: the agent loop runs at most 5 times. This prevents an
# infinite loop if the model keeps calling tools and never answers.
MAX_ITERATIONS = 5


# =============================================================================
# TOOLS
#
# @tool reads 3 things from the function and builds a "schema" (a JSON
# description) that is sent to the LLM:
#   - the function NAME          -> tool name ("get_product_price")
#   - the TYPE HINTS (str, float) -> argument types
#   - the DOCSTRING              -> description: this is how the LLM knows
#                                   WHAT the tool is for and WHEN to use it.
# That is why we got the earlier error: without a docstring, the LLM would
# have no description at all.
# =============================================================================

@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog.

    Args:
        product: Product name, e.g. "laptop", "headphones" or "keyboard".

    Returns:
        The product price, or 0 if the product is not found.
    """
    # Fake "catalog". In a real project this would be a database/API query.
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    # `product` is a VARIABLE (no quotes): .get looks up its VALUE, e.g.
    # "laptop", not the literal word "product". That value was chosen by
    # the LLM and passed in by tool_to_use.invoke(tool_args) further below.
    # .get(key, default): if the product does not exist, return 0 instead
    # of raising an error.
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the discounted price.

    Args:
        price: The original price.
        discount_tier: Discount tier: "bronze" (5%), "silver" (12%) or "gold" (23%).

    Returns:
        The price after the discount, rounded to 2 decimal places.
    """
    # Discount percentage for each tier.
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    # Unknown tier -> 0% discount.
    discount = discount_percentages.get(discount_tier, 0)
    print(f"discount: {discount}")
    # E.g. gold (23%) -> price * (1 - 0.23) = price * 0.77
    # round(..., 2) keeps 2 decimal places (cents).
    # The math is done here, in Python, because small LLMs get math wrong.
    return round(price * (1 - discount / 100), 2)


# =============================================================================
# AGENT LOOP
# =============================================================================

# Everything that happens inside run_agent shows up grouped in LangSmith
# under the name "LangChain Agent Loop".
@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    # List of tools available to the agent.
    # NOTE: no parentheses! We are STORING the functions in a list, not
    # calling them. They only get called later, with arguments, in
    # tool_to_use.invoke(tool_args).
    tools = [get_product_price, apply_discount]

    # Dictionary {tool_name: tool_object}. When the LLM says "I want the
    # tool 'get_product_price'", we use this dictionary to find the function.
    # Result: {"get_product_price": <tool>, "apply_discount": <tool>}
    tools_dict = {t.name: t for t in tools }

    # Create the model. temperature=0 -> more deterministic answers
    # (less "creative"), which is what we want for following rules.
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)

    # bind_tools "attaches" the tool schemas to the model. From now on,
    # every call to llm_with_tools also sends the list of tools, and the
    # model can answer with tool_calls.
    # The model only receives the DESCRIPTION of the tools, never the code.
    # (The original `llm` still knows nothing about the tools.)
    llm_with_tools = llm.bind_tools(tools)

    print(question)

    # The conversation HISTORY. The LLM has no memory between calls:
    # on every .invoke we send the ENTIRE conversation again. That is why
    # we keep appending messages to this list at each step.
    messages = [
       # System instructions: define the agent's role and rules.
       # Small models tend to "guess" prices or do the math in their head,
       # so the rules are very explicit.
       # The tool names mentioned here (get_product_price, apply_discount)
       # must be IDENTICAL to the function names: the model tends to copy
       # the name from the prompt, and a different name would make
       # tools_dict.get() fail.
       SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        # The user's question.
        HumanMessage(content=question),
    ]

    # range(1, 6) -> 1, 2, 3, 4, 5. Each round = one trip to the LLM.
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        # Send the whole history to the model. We get back an AIMessage with:
        #   .content    -> the answer text
        #   .tool_calls -> list of tool requests (may be empty)
        # THIS is where the LLM chooses the tool AND the argument values,
        # e.g. {"product": "laptop"}.
        ai_message = llm_with_tools.invoke(messages)

        # Each tool_call is a dict roughly like this:
        #   {"name": "get_product_price",
        #    "args": {"product": "laptop"},
        #    "id": "call_abc123"}
        tool_calls = ai_message.tool_calls

        # If the model did NOT ask for any tool, it is answering the user
        # directly -> this is the final answer, we leave the loop.
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # The model may ask for several tools at once, but here we only
        # handle the FIRST one. This forces one step at a time (first the
        # price, then the discount), which helps small models stay on track.
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")          # which tool
        tool_args = tool_call.get("args", {})      # with which arguments
        tool_call_id = tool_call.get("id")         # unique id of this request

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        # Look up the tool by name. If the model "made up" a name that
        # does not exist, stop with an error.
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        # HERE the Python function actually runs, with its parameters filled.
        # .invoke takes the args dict and matches each key to the parameter
        # with the same name:
        #   get_product_price.invoke({"product": "laptop"})
        #   is the same as get_product_price(product="laptop") -> 1299.99
        # "observation" is the classic ReAct name: what the agent "observed"
        # after acting.
        observation = tool_to_use.invoke(tool_args)

        print(f"  [Tool Result] {observation}")

        # Update the history with TWO messages, in this order:
        # 1) The model's own request (AIMessage containing the tool_call).
        messages.append(ai_message)
        # 2) The tool's result. tool_call_id links this result to the
        #    request above — that is how the model knows "this 1299.99 is
        #    the answer to that call". content must be a string.
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
        # Back to the top of the for loop: the model now sees the result
        # and decides the next step (call another tool or give the final
        # answer).

    # If we got here, all 5 rounds ran out without a final answer.
    print("ERROR: Max iterations reached without a final answer")
    return None


# This block only runs when you execute the file directly
# (python disccount.py), not when it is imported by another file.
if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    # Expected flow:
    #   Iteration 1: LLM asks for get_product_price(product="laptop") -> 1299.99
    #   Iteration 2: LLM asks for apply_discount(price=1299.99, discount_tier="gold") -> 1000.99
    #   Iteration 3: LLM asks for no tool -> gives the final text answer with the price.
    result = run_agent("what is the price of a laptop after  applying a gold  discount ?")
