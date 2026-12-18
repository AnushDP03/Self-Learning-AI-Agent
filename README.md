# 🧠 Self-Learning AI Agent

An intelligent, locally running AI chatbot built using Python and Ollama. The system can learn from documents, maintain conversation history, retrieve relevant knowledge, and improve its responses using stored information.

## 🚀 Project Overview

The **Self-Learning AI Agent** is a personal AI-powered educational chatbot designed to learn from different knowledge sources and provide meaningful responses to user questions.

Unlike a basic chatbot, this system maintains conversation history, processes learning materials, and retrieves relevant information when answering questions.

The project uses a locally running Large Language Model (LLM) through Ollama, making it possible to interact with the chatbot without depending entirely on cloud-based AI services.

## ✨ Key Features

- **AI-Powered Conversations:** Interact with an intelligent chatbot using natural language.
- **Document Learning:** Learn from PDF, DOCX, and TXT files.
- **Knowledge Management:** Store and retrieve information from learning materials.
- **Semantic Search:** Find relevant information using sentence embeddings.
- **Conversation Memory:** Maintain previous conversation context.
- **Online Learning:** Support learning information from online sources.
- **Topic Management:** View previously learned topics.
- **Knowledge Forgetting:** Remove previously learned online topics.
- **Local AI Processing:** Use Ollama to run the language model locally.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Ollama | Local LLM execution |
| Llama 3.2 (3B) | AI language model |
| Sentence Transformers | Semantic embeddings |
| all-MiniLM-L6-v2 | Text embedding model |
| PyPDF | PDF document processing |
| python-docx | DOCX document processing |
| JSON | Conversation and memory storage |

## 📂 Project Structure

```text
Self-Learning-AI-Agent/
│
├── knowledge/
│   ├── java_basics.docx
│   ├── python_basics.txt
│   └── python_learning_sample.pdf
│
├── chat_agent.py
├── chat_agent_backup.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AnushDP03/Self-Learning-AI-Agent.git
```

### 2. Navigate to the Project Directory

```bash
cd Self-Learning-AI-Agent
```

### 3. Install Python

Install Python 3.11 or a compatible version.

### 4. Install Ollama

Download and install Ollama:

https://ollama.com/

### 5. Download the AI Model

Open your terminal and execute:

```bash
ollama pull llama3.2:3b
```

### 6. Start Ollama

```bash
ollama serve
```

If Ollama is already running in the background, you can skip this step.

### 7. Install Required Python Packages

Install the dependencies used by the project:

```bash
pip install sentence-transformers pypdf python-docx requests
```

### 8. Run the Application

```bash
python chat_agent.py
```

## 💡 Main Functionalities

The chatbot supports different learning and knowledge-management operations.

- Ask questions and receive AI-generated responses.
- Learn from supported educational documents.
- Retrieve previously learned information.
- Maintain conversation context.
- Learn information from online sources.
- View learned topics.
- Forget previously learned online topics.

Example learning commands:

```text
learn online <topic>
```

```text
learned topics
```

```text
forget online <topic>
```

## 🔒 Privacy and Security

- The language model runs locally through Ollama.
- Personal conversation history is stored locally.
- Chat memory files are excluded from the public GitHub repository.
- API credentials should be stored securely and should never be committed to GitHub.

## 🔮 Future Enhancements

- Develop a modern web-based user interface.
- Add voice input and voice responses.
- Support additional document formats.
- Improve long-term knowledge management.
- Add advanced retrieval-augmented generation (RAG).
- Implement user authentication and multiple user profiles.
- Improve contextual understanding and response accuracy.

## 👨‍💻 Developer

**Anush D Poojary**

Artificial Intelligence and Machine Learning Engineering Student

GitHub: https://github.com/AnushDP03

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub!

---

**Built with Python, Ollama and AI.**
