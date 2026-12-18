import json
from pathlib import Path
from datetime import datetime

MEMORY_FILE = Path(__file__).with_name("chat_memory.json")


def load_memory():
    if MEMORY_FILE.exists():
        try:
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            return {
                "facts": data.get("facts", {}),
                "learned_replies": data.get("learned_replies", {}),
            }
        except (json.JSONDecodeError, OSError):
            pass
    return {"facts": {}, "learned_replies": {}}


def save_memory():
    MEMORY_FILE.write_text(json.dumps(memory, indent=4), encoding="utf-8")


memory = load_memory()


def respond(message):
    text = message.strip()
    lower = text.lower()

    # Calculator tool
    if lower.startswith("calculate "):
        expression = text[10:].strip()
        allowed = set("0123456789+-*/(). %")
        if not expression or not all(char in allowed for char in expression):
            return "Please enter a valid arithmetic expression."
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return f"The answer is {result}"
        except (SyntaxError, ZeroDivisionError, TypeError):
            return "I couldn't calculate that expression."

    # Respond using a reply taught by the user
    if lower in memory["learned_replies"]:
        return memory["learned_replies"][lower]

    # Remember information
    if lower.startswith("remember "):
        fact = text[9:].strip()
        if "=" not in fact:
            return "Use this format: remember name = Anush"
        key, value = fact.split("=", 1)
        key, value = key.strip().lower(), value.strip()
        if not key or not value:
            return "Please provide both a name and a value."
        memory["facts"][key] = value
        save_memory()
        return f"Okay, I'll remember {key} = {value}"

    # Forget a saved fact or taught reply
    if lower.startswith("forget fact "):
        key = text[len("forget fact "):].strip().lower()
        if not key:
            return "Use: forget fact name"
        if key not in memory["facts"]:
            return f"I don't have a fact called {key}."
        del memory["facts"][key]
        save_memory()
        return f"Forgot the fact: {key}"

    if lower.startswith("forget reply "):
        question = text[len("forget reply "):].strip().lower()
        if not question:
            return "Use: forget reply who created you"
        if question not in memory["learned_replies"]:
            return f"I don't have a learned reply for: {question}"
        del memory["learned_replies"][question]
        save_memory()
        return f"Forgot the reply for: {question}"

    # Show saved information
    if lower in ("memory", "show memory"):
        if not memory["facts"] and not memory["learned_replies"]:
            return "My memory is empty. Teach me something!"
        lines = [f"{key}: {value}" for key, value in memory["facts"].items()]
        lines.extend(f"Reply to '{key}': {value}" for key, value in memory["learned_replies"].items())
        return "\n".join(lines)

    # Teach a new response
    if lower.startswith("teach "):
        lesson = text[6:]
        if "=>" not in lesson:
            return "Use: teach hello => Hello! How are you?"
        question, answer = lesson.split("=>", 1)
        question, answer = question.strip().lower(), answer.strip()
        if not question or not answer:
            return "Please provide both a message and a reply."
        memory["learned_replies"][question] = answer
        save_memory()
        return f"Learned a reply for: {question}"

    # Tell the time
    if lower in ("time", "what time is it?"):
        return datetime.now().strftime("It is %I:%M %p.")

    # Basic conversation
    if any(word in lower for word in ("hello", "hi", "hey")):
        return "Hello! I'm your local AI agent. What shall we learn?"
    if "your name" in lower:
        return "I'm your self-learning Python agent."
    if "how are you" in lower:
        return "I'm running well! What would you like to do?"
    if lower in ("help", "commands"):
        return (
            "Commands:\n"
            "remember name = Anush\n"
            "memory\n"
            "forget fact name\n"
            "teach hello => Hello there!\n"
            "forget reply hello\n"
            "time\n"
            "exit"
        )
    return (
        "I don't know how to answer that yet.\n"
        "You can teach me using:\n"
        "teach your message => my reply"
    )


if __name__ == "__main__":
    print("Self-Learning AI Agent")
    print("Type 'help' to see commands, or 'exit' to quit.")
    while True:
        user_message = input("\nYou: ").strip()
        if user_message.lower() == "exit":
            print("Agent: Goodbye! My saved memory will be here next time.")
            break
        if user_message:
            print("Agent:", respond(user_message))
