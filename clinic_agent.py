"""Lesson 1: A local, read-only clinic AI agent.
All veterinary visits are fictional.

Pseudocode:
1. Ask for a question.
2. Let Llama choose an allowed tool using JSON.
3. Run the selected Python function on the CSV.
4. Show the tool name and its exact result.
"""

import csv
import json
import re 
from decimal import Decimal
from io import StringIO
from urllib.request import Request, urlopen


# Sample veterinary clinic dataset
DATA = """visit_id,cat,paid_usd
1,Luna,125.00
2,Milo,250.00
3,Luna,175.00
4,Bella,400.00
5,Oliver,300.00
"""

VISITS = list(csv.DictReader(StringIO(DATA)))


# Tool 1: Calculate total revenue
def total_revenue():
    total = sum(Decimal(row["paid_usd"]) for row in VISITS)
    return f"Total revenue: ${total:,.2f}"


# Tool 2: Count all visits
def count_visits():
    return f"Visits: {len(VISITS)}"


# Tool 3: Count distinct cats
def count_cats():
    cats = {row["cat"] for row in VISITS}
    return f"Distinct cats: {len(cats)}"


# Register available tools
TOOLS = {
    "total_revenue": total_revenue,
    "count_visits": count_visits,
    "count_cats": count_cats
}


# Ask the AI model to select a tool
def choose_tool(question):

    schema = {
        "type": "object",
        "required": ["tool"],
        "properties": {
            "tool": {
                "type": "string",
                "enum": list(TOOLS) + ["unsupported"]
            }
        }
    }

    instructions = (
        "Choose one tool for the entire clinic dataset. "
        "total_revenue sums all payments. "
        "count_visits counts visits including repeats. "
        "count_cats counts distinct cats. "
        "For filtered questions, multiple requests "
        "or anything else use unsupported. "
        "Return a JSON object with the key tool."
    )

    # Prepare the REST API request
    payload = {
        "model": "llama3.2:3b",
        "stream": False,
        "format": schema,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": question}
        ]
    }

    # Connect to the local Ollama server
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}
    )

    # Receive the AI response
    with urlopen(request, timeout=120) as response:
        answer = json.load(response)["message"]["content"]

    return json.loads(answer)["tool"]

# Guardrail: Detect unsupported date restrictions
def asks_for_date(question):
    pattern = (
        r"\b(today|yesterday|tomorrow|tonight|daily|weekly|monthly|yearly|"
        r"days?|weeks?|weekends?|months?|quarters?|years?|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"january|february|march|april|may|june|july|august|september|"
        r"october|november|december|q[1-4]|\d{4}|\d{1,2}[/-]\d{1,2})\b"
    )
    return bool(re.search(pattern, question, re.IGNORECASE))


# Main program
def main():

    print("Welcome to Jerry's Veterinary Clinic AI Agent!")
    print("Ask about revenue, visits or distinct cats.")
    print("Type quit to exit.")

    while True:

        question = input("You> ").strip()

        if question.lower() in ("quit", "exit"):
            break

        if not question:
            continue
        # Reject unsupported date-based questions
        if asks_for_date(question):
            print("Unable to answer this question.")
            print("The dataset does not contain visit dates.")
            print("Please ask about all recorded visits.")
            continue
        
        try:
            name = choose_tool(question)
            tool = TOOLS.get(name)

            if tool:
                print("Selected tool:", name)
                print(tool())
            else:
                print("Try asking for one total across all visits.")

        except OSError as error:
            print("Check that Ollama is running.", error)

        except (KeyError, ValueError, TypeError):
            print("Could not read the model's choice.")
            print("Please try rephrasing your question.")


# Start the AI agent
if __name__ == "__main__":
    main()