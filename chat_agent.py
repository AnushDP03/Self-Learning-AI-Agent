import requests

import re

import json

import ast

import operator

from pathlib import Path

from datetime import datetime

from sentence_transformers import SentenceTransformer

from sklearn.metrics.pairwise import cosine_similarity

from pypdf import PdfReader

model = SentenceTransformer("all-MiniLM-L6-v2")

MEMORY_FILE = Path(__file__).with_name("chat_memory.json")

CONVERSATION_FILE = Path(__file__).with_name("conversation_history.json")

MAX_STORED_MESSAGES = 10000  # Up to 5,000 user/assistant exchanges

# --------------------------------

# MEMORY MANAGEMENT

# --------------------------------

def load_memory():

          if MEMORY_FILE.exists():

                    try:

                              data = json.loads(

                                        MEMORY_FILE.read_text(encoding="utf-8")

                              )

                              return {

                                        "facts": data.get("facts", {}),

                                        "learned_replies": data.get("learned_replies", {})

                              }

                    except (json.JSONDecodeError, OSError):

                              pass

          return {

                    "facts": {},

                    "learned_replies": {}

          }

def save_memory():

          MEMORY_FILE.write_text(

                    json.dumps(memory, indent=4),

                    encoding="utf-8"

          )

memory = load_memory()

# Persistent conversation history is stored separately from learned knowledge.

def load_conversation_history():

          """Load recent conversation turns safely from the local JSON file."""

          if not CONVERSATION_FILE.exists():

                    return []



          try:

                    data = json.loads(CONVERSATION_FILE.read_text(encoding="utf-8"))

                    if not isinstance(data, list):

                              return []



                    valid_messages = []

                    for item in data:

                              if not isinstance(item, dict):

                                        continue

                              role = item.get("role")

                              content = item.get("content")

                              if role in ("user", "assistant") and isinstance(content, str) and content.strip():

                                        valid_messages.append({"role": role, "content": content.strip()})



                    return valid_messages[-MAX_STORED_MESSAGES:]

          except (json.JSONDecodeError, OSError, TypeError):

                    print("Warning: Conversation history could not be read. Starting with an empty history.")

                    return []





def save_conversation_history():

          """Save conversation history safely using an atomic file replacement."""

          temporary_file = CONVERSATION_FILE.with_suffix(".tmp")

          try:

                    recent_messages = conversation_history[-MAX_STORED_MESSAGES:]

                    temporary_file.write_text(

                              json.dumps(recent_messages, indent=4, ensure_ascii=False),

                              encoding="utf-8"

                    )

                    temporary_file.replace(CONVERSATION_FILE)

          except OSError as error:

                    print(f"Warning: Could not save conversation history: {error}")

                    try:

                              if temporary_file.exists():

                                        temporary_file.unlink()

                    except OSError:

                              pass





def add_conversation_turn(user_text, assistant_text):

          """Add a completed exchange and persist only useful conversation turns."""

          if not user_text or not assistant_text:

                    return

          conversation_history.append({"role": "user", "content": user_text.strip()})

          conversation_history.append({"role": "assistant", "content": assistant_text.strip()})

          del conversation_history[:-MAX_STORED_MESSAGES]

          save_conversation_history()





conversation_history = load_conversation_history()

# Semantic search over older conversation exchanges.
_conversation_embedding_cache = {"texts": None, "embeddings": None}


def _conversation_pairs(history=None):
    """Convert saved user/assistant messages into searchable exchange records."""
    messages = history if history is not None else conversation_history
    pairs = []
    index = 0
    while index < len(messages) - 1:
        user_item = messages[index]
        assistant_item = messages[index + 1]
        if (
            user_item.get("role") == "user"
            and assistant_item.get("role") == "assistant"
            and user_item.get("content")
            and assistant_item.get("content")
        ):
            question = user_item["content"].strip()
            answer = assistant_item["content"].strip()
            pairs.append({
                "question": question,
                "answer": answer,
                "text": f"Question: {question}\nAnswer: {answer}",
            })
            index += 2
        else:
            index += 1
    return pairs


def find_relevant_conversation_memories(
    question, history=None, top_k=3, min_score=0.32, exclude_recent=10
):
    """Find older exchanges semantically related to the current question."""
    if not question or not question.strip():
        return []

    pairs = _conversation_pairs(history)
    recent_pair_count = max(0, exclude_recent // 2)
    if recent_pair_count:
        pairs = pairs[:-recent_pair_count] if len(pairs) > recent_pair_count else []

    if not pairs:
        return []

    texts = [item["text"] for item in pairs]
    if _conversation_embedding_cache["texts"] != texts:
        _conversation_embedding_cache["texts"] = texts
        _conversation_embedding_cache["embeddings"] = model.encode(
            texts, convert_to_numpy=True
        )

    question_embedding = model.encode([question], convert_to_numpy=True)
    scores = cosine_similarity(
        question_embedding, _conversation_embedding_cache["embeddings"]
    )[0]

    ranked_indices = scores.argsort()[::-1]
    results = []
    for index in ranked_indices:
        score = float(scores[index])
        if score < min_score:
            break
        results.append({
            "question": pairs[index]["question"],
            "answer": pairs[index]["answer"],
            "score": score,
        })
        if len(results) >= top_k:
            break
    return results


def format_conversation_memories(memories):
    """Format retrieved exchanges for inclusion in the Ollama prompt."""
    if not memories:
        return None
    sections = []
    for number, item in enumerate(memories, start=1):
        sections.append(
            f"Past exchange {number} (relevance {item['score']:.2f}):\n"
            f"User asked: {item['question'][:1200]}\n"
            f"Agent answered: {item['answer'][:2200]}"
        )
    return "\n\n".join(sections)


def search_conversation_memories_command(question):
    """Search all saved exchanges, including recent ones, by semantic similarity."""
    memories = find_relevant_conversation_memories(
        question, history=conversation_history, top_k=5,
        min_score=0.25, exclude_recent=0
    )
    if not memories:
        return "I couldn't find a sufficiently related saved conversation."
    lines = ["Relevant saved conversations:"]
    for index, item in enumerate(memories, start=1):
        lines.append(
            f"{index}. You asked: {item['question']}\n"
            f"   Agent answered: {item['answer'][:700]}\n"
            f"   Similarity: {item['score']:.2f}"
        )
    return "\n\n".join(lines)


# --------------------------------

# OLLAMA AI RESPONSE GENERATION

# --------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"

OLLAMA_MODEL = "llama3.2:3b"

def generate_ai_answer(question, context=None, mode=None, history=None, memory_context=None):

          """Generate an answer with recent conversation context for follow-up questions."""

          mode_instructions = {

                    "simple": "Explain in very simple beginner-friendly English.",

                    "detailed": "Give a detailed explanation with clear sections.",

                    "example": "Explain the topic and provide practical examples.",

                    "steps": "Explain the topic in logical numbered steps."

          }

          style = mode_instructions.get(

                    mode,

                    "Give a clear, helpful and natural answer."

          )

          system_prompt = (

                    "You are a helpful educational self-learning AI assistant. "

                    "Answer accurately in clear language and use examples when useful. "

                    "You receive recent conversation messages as part of your input and can read them. "
          "Never claim that you cannot access or retrieve messages included in the input. "
          "Use those messages to understand "

                    "follow-up questions and references such as 'it', 'its', 'they', "

                    "'those types', 'the second one', and 'explain more'. "

                    "When a follow-up does not name its subject, use the most relevant "

                    "recent topic from the conversation. Do not ask what the user means "

                    "if the previous messages make the topic reasonably clear. "

                    "If the conversation does not provide enough context, ask one short "

                    "clarifying question. "

                    "For machine learning and data science, keep training, validation, and "

                    "test data separate: train the model on training data, use validation "

                    "data for tuning, and reserve test data for final unbiased evaluation. "

                    "Never recommend training or tuning on the test set. "

                    "If you are uncertain about a fact, say so rather than inventing details. "

                    + style

          )

          if context:

                    user_prompt = (

                              f"Current question: {question}\n\n"

                              f"Relevant learned information (use as the main source):\n"

                              f"{context[:9000]}"

                    )

          else:

                    user_prompt = question

          if memory_context:
                    user_prompt += (
                              "\n\nRelevant older conversation memories "
                              "(use only when they help answer the current question):\n"
                              + memory_context[:7000]
                    )

          messages = [{"role": "system", "content": system_prompt}]

          # Include only the most recent messages to keep the prompt manageable.

          for item in (history or [])[-10:]:

                    if item.get("role") in ("user", "assistant") and item.get("content"):

                              messages.append({

                                        "role": item["role"],

                                        "content": item["content"][:4000]

                              })

          messages.append({"role": "user", "content": user_prompt})

          try:

                    response = requests.post(

                              OLLAMA_URL,

                              json={

                                        "model": OLLAMA_MODEL,

                                        "messages": messages,

                                        "stream": False

                              },

                              timeout=180

                    )

                    response.raise_for_status()

                    answer = response.json()["message"]["content"].strip()

                    return answer if answer else None

          except requests.RequestException as error:

                    print(f"Ollama connection error: {error}")

                    return None

          except (KeyError, ValueError, TypeError):

                    print("Ollama returned an unexpected response.")

                    return None

def learn_from_pdfs():

          knowledge_folder = Path(__file__).parent / "knowledge"

          if not knowledge_folder.exists():

                    return "Knowledge folder not found."

          pdf_files = list(knowledge_folder.glob("*.pdf"))

          if not pdf_files:

                    return "No PDF documents found."

          old_keys = [

                    key for key in memory["learned_replies"]

                    if key.startswith("pdf:")

          ]

          for key in old_keys:

                    del memory["learned_replies"][key]

          learned_count = 0

          for pdf_file in pdf_files:

                    try:

                              reader = PdfReader(str(pdf_file))

                              for page_number, page in enumerate(reader.pages, start=1):

                                        content = page.extract_text()

                                        if not content or not content.strip():

                                                  continue

                                        sections = re.split(

                                                  r"(?m)(?=^\s*\d+(?:\.\d+)*[.)]?\s+)",

                                                  content

                                        )

                                        for index, section in enumerate(sections, start=1):

                                                  lines = section.strip().splitlines()

                                                  if not lines:

                                                            continue

                                                  heading = lines[0].strip()

                                                  body = " ".join(

                                                            line.strip() for line in lines[1:]

                                                  ).strip()

                                                  if not body:

                                                            body = heading

                                                            heading = "General information"

                                                  key = (

                                                            f"pdf:{pdf_file.stem}:"

                                                            f"{page_number}:{index}"

                                                  )

                                                  memory["learned_replies"][key] = json.dumps({

                                                            "heading": heading,

                                                            "content": body

                                                  })

                                                  learned_count += 1

                    except Exception as error:

                              print(f"Could not read {pdf_file.name}: {error}")

          save_memory()

          return f"Successfully learned {learned_count} sections from PDFs."

# --------------------------------

# LEARN FROM WORD DOCUMENTS

# --------------------------------

def learn_from_word_documents():

          from docx import Document

          knowledge_folder = Path(__file__).parent / "knowledge"

          if not knowledge_folder.exists():

                    return "Knowledge folder not found."

          word_files = list(knowledge_folder.glob("*.docx"))

          if not word_files:

                    return "No Word documents found."

          old_keys = [

                    key for key in memory["learned_replies"]

                    if key.startswith("word:")

          ]

          for key in old_keys:

                    del memory["learned_replies"][key]

          learned_count = 0

          for word_file in word_files:

                    try:

                              document = Document(str(word_file))

                              paragraphs = [

                                        paragraph.text.strip()

                                        for paragraph in document.paragraphs

                                        if paragraph.text.strip()

                              ]

                              for index, paragraph in enumerate(paragraphs, start=1):

                                        key = f"word:{word_file.stem}:{index}"

                                        memory["learned_replies"][key] = paragraph

                                        learned_count += 1

                    except Exception as error:

                              print(f"Could not read {word_file.name}: {error}")

          save_memory()

          return f"Successfully learned {learned_count} sections from Word documents."

# --------------------------------

# LEARN FROM TEXT DOCUMENTS

# --------------------------------

def learn_from_documents():

          knowledge_folder = Path(__file__).parent / "knowledge"

          if not knowledge_folder.exists():

                    return "Knowledge folder not found."

          documents = list(knowledge_folder.glob("*.txt"))

          if not documents:

                    return "No text documents found."

          old_keys = [

                    key for key in memory["learned_replies"]

                    if key.startswith("document:")

          ]

          for key in old_keys:

                    del memory["learned_replies"][key]

          learned_count = 0

          for document in documents:

                    try:

                              content = document.read_text(encoding="utf-8")

                              paragraphs = [

                                        paragraph.strip()

                                        for paragraph in content.split("\n\n")

                                        if paragraph.strip()

                              ]

                              for index, paragraph in enumerate(paragraphs, start=1):

                                        key = f"document:{document.stem}:{index}"

                                        memory["learned_replies"][key] = paragraph

                                        learned_count += 1

                    except OSError:

                              continue

          save_memory()

          return f"Successfully learned {learned_count} sections from text documents."

# --------------------------------

# ONLINE LEARNING

# --------------------------------

def learn_from_web(topic):

          if not topic.strip():

                    return "Please enter a topic to learn."

          url = "https://en.wikipedia.org/w/api.php"

          params = {

                    "action": "query",

                    "format": "json",

                    "prop": "extracts",

                    "explaintext": True,

                    "exintro": True,

                    "titles": topic,

                    "redirects": 1

          }

          headers = {

                    "User-Agent": "SelfLearningAIAgent/1.0"

          }

          try:

                    response = requests.get(

                              url,

                              params=params,

                              headers=headers,

                              timeout=15

                    )

                    response.raise_for_status()

                    data = response.json()

                    pages = data["query"]["pages"]

                    page = next(iter(pages.values()))

                    content = page.get("extract", "").strip()

                    title = page.get("title", topic)

                    if not content:

                              return f"No information found for {topic}."

                    key = f"web:{title.lower()}"

                    memory["learned_replies"][key] = content

                    save_memory()

                    return f"Successfully learned about {title} from Wikipedia."

          except requests.RequestException:

                    return "Internet connection or website request failed."

          except (KeyError, ValueError, StopIteration):

                    return "Could not retrieve information about that topic."

# --------------------------------

# SHOW LEARNED TOPICS

# --------------------------------

def show_learned_topics():

          learned_replies = memory["learned_replies"]

          if not learned_replies:

                    return "I haven't learned anything yet."

          topics = []

          for key in learned_replies:

                    if key.startswith("web:"):

                              topic = key[4:].replace("_", " ").title()

                              topics.append(f"Wikipedia: {topic}")

                    elif key.startswith("pdf:"):

                              parts = key.split(":")

                              if len(parts) > 1:

                                        topics.append(f"PDF: {parts[1]}")

                    elif key.startswith("word:"):

                              parts = key.split(":")

                              if len(parts) > 1:

                                        topics.append(f"Word: {parts[1]}")

                    elif key.startswith("document:"):

                              parts = key.split(":")

                              if len(parts) > 1:

                                        topics.append(f"Text: {parts[1]}")

                    else:

                              topics.append(f"Taught: {key}")

          unique_topics = sorted(set(topics))

          return "My learned topics:\n" + "\n".join(

                    f"{index}. {topic}"

                    for index, topic in enumerate(unique_topics, start=1)

          )

# --------------------------------

# FORGET ONLINE KNOWLEDGE

# --------------------------------

def forget_online_topic(topic):

          if not topic.strip():

                    return "Please enter a topic to forget."

          def normalize(value):

                    return " ".join(

                              re.findall(r"[a-z0-9]+", value.lower())

                    )

          requested_topic = normalize(topic)

          matching_key = None

          for key in memory["learned_replies"]:

                    if key.startswith("web:"):

                              saved_topic = key[4:]

                              if normalize(saved_topic) == requested_topic:

                                        matching_key = key

                                        break

          if matching_key is None:

                    return f"I haven't learned this online topic: {topic}"

          del memory["learned_replies"][matching_key]

          save_memory()

          return f"Successfully forgot Wikipedia topic: {topic.title()}."

# --------------------------------

# SEMANTIC MEMORY SEARCH

# --------------------------------

def find_semantic_answer(question):

          learned_replies = {

                    key: value

                    for key, value in memory["learned_replies"].items()

                    if not key.startswith(

                              ("document:", "pdf:", "word:", "web:")

                    )

          }

          if not learned_replies:

                    return None

          questions = list(learned_replies.keys())

          answers = list(learned_replies.values())

          question_embedding = model.encode([question])

          stored_embeddings = model.encode(questions)

          similarities = cosine_similarity(

                    question_embedding,

                    stored_embeddings

          )[0]

          best_index = similarities.argmax()

          best_score = similarities[best_index]

          if best_score >= 0.65:

                    return answers[best_index]

          return None

# --------------------------------

# DOCUMENT AND ONLINE SEARCH

# --------------------------------

def find_document_answer(question, max_sentences=3):

          documents = {

                    key: value

                    for key, value in memory["learned_replies"].items()

                    if key.startswith(

                              ("document:", "pdf:", "word:", "web:")

                    )

          }

          if not documents:

                    return None

          stop_words = {

                    "who", "what", "is", "the", "a", "an",

                    "was", "were", "when", "where", "how",

                    "does", "do", "did", "for", "of", "in",

                    "to", "and", "on", "with", "created",

                    "simple", "example", "explain", "tell",

                    "me", "about", "please", "can", "you",

                    "are", "it", "their", "this", "that",

                    "words", "give", "describe", "detail",

                    "detailed", "deeply", "more", "steps",

                    "step", "beginner", "beginners"

          }

          question_words = set(

                    re.findall(r"\b[a-zA-Z]{3,}\b", question.lower())

          )

          subject_words = question_words - stop_words

          records = []

          for key, value in documents.items():

                    parts = key.split(":")

                    filename = parts[1] if len(parts) > 1 else ""

                    heading = ""

                    content = value

                    if key.startswith("pdf:"):

                              try:

                                        data = json.loads(value)

                                        heading = data.get("heading", "")

                                        content = data.get("content", value)

                              except (json.JSONDecodeError, TypeError):

                                        pass

                    elif key.startswith("web:"):

                              heading = filename.replace("_", " ")

                    if not isinstance(content, str):

                              continue

                    if not content.strip():

                              continue

                    records.append({

                              "filename": filename,

                              "heading": heading,

                              "content": content

                    })

          if not records:

                    return None

          record_texts = [

                    f"{record['heading']} {record['content']}"

                    for record in records

          ]

          question_embedding = model.encode([question])

          record_embeddings = model.encode(record_texts)

          similarities = cosine_similarity(

                    question_embedding,

                    record_embeddings

          )[0]

          best_index = similarities.argmax()

          if similarities[best_index] < 0.35:

                    return None

          best_record = records[best_index]

          content = best_record["content"]

          sentences = re.split(

                    r"(?<=[.!?])\s+",

                    content.strip()

          )

          sentences = [

                    sentence.strip()

                    for sentence in sentences

                    if len(sentence.split()) >= 5

          ]

          if not sentences:

                    return None

          sentence_embeddings = model.encode(sentences)

          sentence_similarities = cosine_similarity(

                    question_embedding,

                    sentence_embeddings

          )[0]

          scored_sentences = []

          for index, sentence in enumerate(sentences):

                    sentence_words = set(

                              re.findall(

                                        r"\b[a-zA-Z]{3,}\b",

                                        sentence.lower()

                              )

                    )

                    matching_words = subject_words & sentence_words

                    keyword_score = (

                              len(matching_words) / len(subject_words)

                              if subject_words else 0

                    )

                    semantic_score = sentence_similarities[index]

                    final_score = (

                              semantic_score * 0.7

                              + keyword_score * 0.3

                    )

                    if final_score >= 0.25:

                              scored_sentences.append(

                                        (final_score, index, sentence)

                              )

          if not scored_sentences:

                    return None

          scored_sentences.sort(

                    key=lambda item: item[0],

                    reverse=True

          )

          selected = scored_sentences[:max_sentences]

          selected.sort(key=lambda item: item[1])

          answer = " ".join(

                    sentence

                    for score, index, sentence in selected

          )

          return answer

# --------------------------------

# SIMPLE LANGUAGE DETECTION

# --------------------------------

def is_simple_request(question):

          question = question.lower()

          simple_phrases = [

                    "in simple words",

                    "explain simply",

                    "explain in simple words",

                    "like a beginner",

                    "easy explanation",

                    "in easy words",

                    "explain for beginners",

                    "explain in easy words",

                    "simple explanation",

                    "simply explain"

          ]

          if any(

                    phrase in question

                    for phrase in simple_phrases

          ):

                    return True

          if re.search(

                    r"\bexplain\b.+\bsimply\b",

                    question

          ):

                    return True

          return False

# --------------------------------

# SIMPLE ANSWER GENERATION

# --------------------------------

def make_simple_answer(question, answer):

          if not is_simple_request(question):

                    return answer

          question_lower = question.lower()

          explanations = {

                    "quantum computing": (

                              "Quantum computing is a different way of making computers work. "

                              "Normal computers use bits that are either 0 or 1. "

                              "Quantum computers use special units called qubits. "

                              "Qubits can use quantum effects to process information in "

                              "ways that ordinary computers cannot easily copy. "

                              "They may help solve certain special scientific and mathematical problems."

                    ),

                    "qubit": (

                              "A qubit is the basic unit of information in a quantum computer. "

                              "A normal computer bit is either 0 or 1. "

                              "A qubit can exist in a combination of possible states before it is measured. "

                              "This special property helps quantum computers process information differently."

                    ),

                    "superposition": (

                              "Superposition is a special property of quantum physics. "

                              "It means a quantum object can exist in a combination of possible states. "

                              "When we measure it, we get one definite result."

                    ),

                    "entanglement": (

                              "Quantum entanglement is a special connection between quantum objects. "

                              "When two objects are entangled, their measurement results are connected, "

                              "even when they are far apart."

                    ),

                    "python": (

                              "Python is a programming language. "

                              "It is used to create websites, applications, automation tools and AI systems. "

                              "Python is popular because its code is easy to read and understand."

                    )

          }

          topic_aliases = {

                    "quantum computing": [

                              "quantum computing",

                              "quantum computer"

                    ],

                    "qubit": [

                              "qubit",

                              "quantum bit"

                    ],

                    "superposition": [

                              "superposition"

                    ],

                    "entanglement": [

                              "entanglement"

                    ],

                    "python": [

                              "python programming",

                              "python language",

                              "python"

                    ]

          }

          for topic, aliases in topic_aliases.items():

                    for alias in aliases:

                              if alias in question_lower:

                                        return explanations[topic]

          if answer:

                    return (

                              "Here is the information I learned:\n"

                              + answer

                    )

          return None

# --------------------------------

# DYNAMIC EXPLANATION MODES

# --------------------------------

def detect_explanation_mode(question):

          text = question.lower().strip()

          patterns = {

                    "simple": [

                              r"\bin simple words\b",

                              r"\bsimply\b",

                              r"\bin easy words\b",

                              r"\blike a beginner\b",

                              r"\bfor beginners\b",

                              r"\beasy explanation\b"

                    ],

                    "detailed": [

                              r"\bin detail\b",

                              r"\bdetailed explanation\b",

                              r"\bexplain deeply\b",

                              r"\bmore details\b"

                    ],

                    "example": [

                              r"\bwith example\b",

                              r"\bwith examples\b",

                              r"\bgive an example\b",

                              r"\bshow me an example\b"

                    ],

                    "steps": [

                              r"\bstep by step\b",

                              r"\bstep-by-step\b",

                              r"\bin steps\b",

                              r"\bexplain the steps\b"

                    ]

          }

          for mode, phrases in patterns.items():

                    for phrase in phrases:

                              if re.search(phrase, text):

                                        return mode

          return None

# --------------------------------

# EXTRACT TOPIC FROM QUESTION

# --------------------------------

def extract_topic(question):

          text = question.lower().strip()

          phrases_to_remove = [

                    r"\bin simple words\b",

                    r"\bsimply\b",

                    r"\bin easy words\b",

                    r"\blike a beginner\b",

                    r"\bfor beginners\b",

                    r"\beasy explanation\b",

                    r"\bin detail\b",

                    r"\bdetailed explanation\b",

                    r"\bexplain deeply\b",

                    r"\bmore details\b",

                    r"\bwith examples\b",

                    r"\bwith example\b",

                    r"\bgive an example\b",

                    r"\bshow me an example\b",

                    r"\bstep by step\b",

                    r"\bstep-by-step\b",

                    r"\bin steps\b",

                    r"\bexplain the steps\b"

          ]

          for phrase in phrases_to_remove:

                    text = re.sub(

                              phrase,

                              "",

                              text,

                              flags=re.IGNORECASE

                    )

          text = re.sub(

                    r"^(explain|describe|tell me about|what is|what are)\s+",

                    "",

                    text,

                    flags=re.IGNORECASE

          )

          return text.strip(" ?.,!")

# --------------------------------

# FORMAT EXPLANATION

# --------------------------------

def format_explanation(question, answer):

          mode = detect_explanation_mode(question)

          if not answer:

                    return None

          sentences = re.split(

                    r"(?<=[.!?])\s+",

                    answer.strip()

          )

          sentences = [

                    sentence.strip()

                    for sentence in sentences

                    if sentence.strip()

          ]

          if not sentences:

                    return None

          if mode == "simple":

                    return (

                              "Simple explanation:\n"

                              + " ".join(sentences[:3])

                    )

          elif mode == "detailed":

                    return (

                              "Detailed explanation:\n"

                              + " ".join(sentences[:6])

                    )

          elif mode == "example":

                    example_sentences = [

                              sentence for sentence in sentences

                              if re.search(

                                        r"\b(example|for instance|such as|e\.g\.)",

                                        sentence,

                                        re.IGNORECASE

                              )

                    ]

                    if example_sentences:

                              return (

                                        "Examples from my learned information:\n"

                                        + " ".join(example_sentences[:3])

                              )

                    return (

                              "My learned information does not contain "

                              "a specific example for this topic.\n\n"

                              "Learned information:\n"

                              + " ".join(sentences[:3])

                    )

          elif mode == "steps":

                    return (

                              "Step-by-step explanation:\n"

                              + "\n".join(

                                        f"{index}. {sentence}"

                                        for index, sentence in enumerate(

                                                  sentences[:6],

                                                  start=1

                                        )

                              )

                    )

          return answer

# --------------------------------

# AUTOMATIC TOPIC DETECTION

# --------------------------------

def detect_topic(question):

          cleaned = re.sub(

                    r"[?!.,]",

                    "",

                    question

          ).strip()

          patterns = [

                    r"^(?:what is|what are|who is|who was|who created|explain|define|tell me about)\s+(?:the\s+)?(.+)$",

                    r"^(?:how does|how do)\s+(.+)$"

          ]

          for pattern in patterns:

                    match = re.match(

                              pattern,

                              cleaned,

                              re.IGNORECASE

                    )

                    if match:

                              return match.group(1).strip()

          return None


def is_follow_up_question(question):
    """Identify short questions that rely on an earlier topic."""
    value = question.lower().strip()
    return bool(
        re.search(
            r"\b(it|its|they|them|those|these|that|this|former|latter|second|first)\b",
            value
        )
        or value.startswith((
            "what about", "and ", "also ", "explain more",
            "tell me more", "give more", "what are the types",
            "explain the types", "give examples", "more examples"
        ))
    )


def resolve_follow_up_question(question, history):
    """Resolve pronouns using the most recent clear user-stated topic."""
    if not is_follow_up_question(question):
        return question

    ignored = {
        "help", "commands", "time", "date", "memory", "show memory",
        "conversation history", "show conversation history",
        "clear history", "clear conversation", "clear conversation history",
        "exit", "/exit", "quit", "/quit"
    }

    for item in reversed(history or []):
        if item.get("role") != "user":
            continue

        previous = item.get("content", "").strip()
        if not previous or previous.lower().strip() in ignored:
            continue
        if is_follow_up_question(previous):
            continue

        topic = detect_topic(previous)
        if not topic:
            topic = extract_topic(previous)
        topic = topic.strip(" ?.,!") if topic else ""

        if topic and topic.lower() not in {
            "it", "its", "they", "them", "this", "that", "those", "these"
        }:
            return (
                f"{question}\n\n"
                f"CONVERSATION CONTEXT: The previous topic is '{topic}'. "
                f"Interpret the current question as referring to '{topic}'. "
                f"Answer the question specifically about '{topic}'."
            )

    return question


# --------------------------------

# MAIN RESPONSE FUNCTION

# --------------------------------

def safe_calculate(expression):

          """Evaluate basic arithmetic without executing arbitrary Python code."""

          operators = {

                    ast.Add: operator.add,

                    ast.Sub: operator.sub,

                    ast.Mult: operator.mul,

                    ast.Div: operator.truediv,

                    ast.FloorDiv: operator.floordiv,

                    ast.Mod: operator.mod,

                    ast.Pow: operator.pow,

                    ast.UAdd: operator.pos,

                    ast.USub: operator.neg,

          }

          def evaluate(node):

                    if isinstance(node, ast.Expression):

                              return evaluate(node.body)

                    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):

                              return node.value

                    if isinstance(node, ast.BinOp) and type(node.op) in operators:

                              left = evaluate(node.left)

                              right = evaluate(node.right)

                              if isinstance(node.op, ast.Pow) and abs(right) > 100:

                                        raise ValueError("Exponent is too large.")

                              result = operators[type(node.op)](left, right)

                              if isinstance(result, (int, float)) and abs(result) > 1e100:

                                        raise ValueError("Result is too large.")

                              return result

                    if isinstance(node, ast.UnaryOp) and type(node.op) in operators:

                              return operators[type(node.op)](evaluate(node.operand))

                    raise ValueError("Only basic arithmetic is allowed.")

          tree = ast.parse(expression, mode="eval")

          return evaluate(tree)

def respond(message):

          text = message.strip()

          text = re.sub(r"^(?:you|user)\s*:\s*", "", text, flags=re.IGNORECASE).strip()

          lower = text.lower()

          if not text or lower in ("...", "agent: ...", "you: ...", "agent:", "you:"):

                    return "Please enter a complete question or message."

          if lower == "conversation memory":
                    exchanges = len(_conversation_pairs())
                    return (
                              f"Saved conversation memory: {exchanges} exchanges "
                              f"({len(conversation_history)} messages).\\n"
                              f"File: {CONVERSATION_FILE}"
                    )

          if lower.startswith("search conversations "):
                    search_text = text[len("search conversations "):].strip()
                    if not search_text:
                              return "Use: search conversations machine learning"
                    try:
                              return search_conversation_memories_command(search_text)
                    except Exception as error:
                              return f"Conversation search failed: {error}"

          # -------------------- Explicit learning and memory commands --------------------

          if lower in ("conversation history", "show conversation history"):

                    if not conversation_history:

                              return "I don't have any saved conversation history yet."

                    recent = conversation_history[-10:]

                    lines = []

                    for item in recent:

                              label = "You" if item["role"] == "user" else "Agent"

                              preview = item["content"]

                              if len(preview) > 350:

                                        preview = preview[:347] + "..."

                              lines.append(f"{label}: {preview}")

                    return "Recent saved conversation:\n" + "\n".join(lines)



          if lower in ("clear history", "clear conversation", "clear conversation history"):

                    conversation_history.clear()

                    save_conversation_history()

                    return "Conversation history cleared. Your learned facts and taught answers are unchanged."



          if lower == "learned topics":

                    return show_learned_topics()

          if lower.startswith("learn online "):

                    return learn_from_web(text[len("learn online "):].strip())

          if lower.startswith("forget online "):

                    return forget_online_topic(text[len("forget online "):].strip())

          if lower == "learn word":

                    return learn_from_word_documents()

          if lower == "learn documents":

                    return learn_from_documents()

          if lower == "learn pdf":

                    return learn_from_pdfs()

          if lower.startswith("calculate "):

                    expression = text[len("calculate "):].strip()

                    try:

                              return f"The answer is {safe_calculate(expression)}"

                    except (SyntaxError, ValueError, TypeError, ZeroDivisionError,

                                        OverflowError, MemoryError):

                              return "I couldn't calculate that. Use basic arithmetic such as: calculate (10 + 5) * 2"

          if lower.startswith("remember "):

                    fact = text[len("remember "):].strip()

                    if "=" not in fact:

                              return "Use: remember name = Anush"

                    key, value = fact.split("=", 1)

                    key, value = key.strip().lower(), value.strip()

                    if not key or not value:

                              return "Please provide both a name and a value."

                    memory["facts"][key] = value

                    save_memory()

                    return f"Okay, I'll remember {key} = {value}"

          if lower.startswith("forget fact "):

                    key = text[len("forget fact "):].strip().lower()

                    if key not in memory["facts"]:

                              return f"I don't have a fact called {key}."

                    del memory["facts"][key]

                    save_memory()

                    return f"Forgot the fact: {key}"

          if lower.startswith("forget reply "):

                    question = text[len("forget reply "):].strip().lower()

                    if question not in memory["learned_replies"]:

                              return f"I don't have a learned reply for: {question}"

                    del memory["learned_replies"][question]

                    save_memory()

                    return f"Forgot the reply for: {question}"

          if lower in ("memory", "show memory"):

                    if not memory["facts"] and not memory["learned_replies"]:

                              return "My memory is empty."

                    lines = [f"{key}: {value}" for key, value in memory["facts"].items()]

                    lines.extend(

                              f"Reply to '{key}': {value}"

                              for key, value in memory["learned_replies"].items()

                    )

                    return "\n".join(lines)

          if lower.startswith("teach "):

                    lesson = text[len("teach "):]

                    if "=>" not in lesson:

                              return "Use: teach hello => Hello! How are you?"

                    question, answer = lesson.split("=>", 1)

                    question, answer = question.strip().lower(), answer.strip()

                    if not question or not answer:

                              return "Please provide both a message and a reply."

                    memory["learned_replies"][question] = answer

                    save_memory()

                    return f"Learned a reply for: {question}"

          if lower.startswith("correct "):

                    correction = text[len("correct "):]

                    if "=>" not in correction:

                              return "Use: correct question => correct answer"

                    question, answer = correction.split("=>", 1)

                    question, answer = question.strip().lower(), answer.strip()

                    if not question or not answer:

                              return "Please provide both a question and correction."

                    memory["learned_replies"][question] = answer

                    save_memory()

                    return f"Correction learned for: {question}"

          # -------------------- Fixed utility responses --------------------

          if lower in ("time", "what time is it?"):

                    return datetime.now().strftime("It is %I:%M %p.")

          if lower in ("date", "today", "what is the date?", "what date is it?"):
                    return datetime.now().strftime("Today is %A, %d %B %Y.")

          if lower in ("help", "commands"):

                    return (

                              "Commands:\n"

                              "remember name = Anush\n"

                              "memory\n"

                              "conversation history\n"

                              "clear history\n"

                              "forget fact name\n"

                              "teach hello => Hello there!\n"

                              "correct hello => Hi there!\n"

                              "forget reply hello\n"

                              "learn documents\nlearn pdf\nlearn word\n"

                              "learn online Python\nlearned topics\nforget online Python\n"

                              "calculate (10 + 20) * 2\n"

                              "Explain Python in simple words\n"

                              "Explain Python in detail\n"

                              "Explain Python with examples\n"

                              "Explain Python step by step\n"

                              "time\nexit"

                    )

          if any(word in lower.split() for word in ("hello", "hi", "hey")):

                    return "Hello! I'm your local AI agent. What shall we learn?"

          if "your name" in lower:

                    return "I'm your self-learning Python agent."

          if "how are you" in lower:

                    return "I'm running well! What would you like to do?"

          # Exact taught response should take priority over generated output.

          if lower in memory["learned_replies"]:

                    return memory["learned_replies"][lower]

          # -------------------- Resolve follow-up and retrieve learned context --------------------
          mode = detect_explanation_mode(text)
          resolved_text = resolve_follow_up_question(text, conversation_history)

          topic = extract_topic(resolved_text) if mode else detect_topic(resolved_text)
          search_question = ("Explain " + topic) if topic else resolved_text
          context = find_document_answer(
                    search_question,
                    max_sentences=8 if mode == "detailed" else 5
          )
          if not context:
                    context = find_semantic_answer(search_question)

          if not context and lower.startswith("what do you know about "):
                    fact_key = lower.replace("what do you know about ", "", 1).strip(" ?.")
                    context = memory["facts"].get(fact_key)

          # -------------------- Retrieve relevant older conversations --------------------
          try:
                    older_memories = find_relevant_conversation_memories(
                              resolved_text,
                              history=conversation_history,
                              top_k=3,
                              min_score=0.32,
                              exclude_recent=10
                    )
                    memory_context = format_conversation_memories(older_memories)
          except Exception as error:
                    print(f"Conversation memory search warning: {error}")
                    memory_context = None

          # -------------------- Ollama response generation --------------------
          ai_answer = generate_ai_answer(
                    resolved_text,
                    context=context,
                    mode=mode,
                    history=conversation_history,
                    memory_context=memory_context
          )
          if ai_answer:

                    add_conversation_turn(text, ai_answer)

                    return ai_answer

          # If Ollama is unavailable, fall back to the existing retrieval/formating code.

          if context:

                    if mode == "simple":

                              simple_answer = make_simple_answer(text, context)

                              if simple_answer:

                                        add_conversation_turn(text, simple_answer)

                                        return simple_answer

                    formatted = format_explanation(text, context)

                    if formatted:

                              add_conversation_turn(text, formatted)

                              return formatted

                    add_conversation_turn(text, context)

                    return context

          if topic:

                    return (

                              f"I couldn't connect to Ollama, and I haven't learned about {topic} yet.\n"

                              f"Start Ollama and try again, or type: learn online {topic}"

                    )

          return (

                    "I couldn't connect to Ollama right now. Please check that Ollama is running "

                    "and that the llama3.2:3b model is installed. You can also teach me using:\n"

                    "teach your message => my reply"

          )

# --------------------------------

# MAIN PROGRAM

# --------------------------------

if __name__ == "__main__":

          print("Self-Learning AI Agent")

          print("Type 'help' to see commands, or 'exit' to quit.")

          if conversation_history:

                    saved_exchanges = len(conversation_history) // 2

                    print(f"Loaded {saved_exchanges} recent conversation exchange(s) from local history.")

          print("Conversation history is saved locally in conversation_history.json.")

          while True:

                    user_message = input("\nYou: ").strip()

                    if user_message.lower() in ("exit", "/exit", "quit", "/quit"):

                              print(

                                        "Agent: Goodbye! My saved memory will be here next time."

                              )

                              break

                    if user_message:

                              print("Agent:", respond(user_message))
