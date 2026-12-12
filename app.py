import os, re, time, base64
from pathlib import Path
import chromadb
import gradio as gr
from google import genai

BASE = Path(__file__).resolve().parent
KB_FILE = BASE / "indian_board_games.md"
IMAGE_FILE = BASE / "image_games.webp"
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in Hugging Face Space Settings > Secrets.")

client = genai.Client(api_key=API_KEY)
LLM_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "gemini-embedding-001"

if not KB_FILE.exists():
    raise FileNotFoundError("Upload indian_board_games.md beside app.py.")

def split_markdown(text, max_words=500):
    sections = re.split(r"(?m)(?=^# )", text)
    chunks = []
    for section in sections:
        words = section.strip().split()
        for i in range(0, len(words), max_words):
            part = " ".join(words[i:i + max_words]).strip()
            if len(part) > 40:
                chunks.append(part)
    return chunks

chunks = split_markdown(KB_FILE.read_text(encoding="utf-8"))
if not chunks:
    raise RuntimeError("The Markdown knowledge base is empty.")

def embed(text):
    result = client.models.embed_content(model=EMBED_MODEL, contents=text)
    if not result.embeddings:
        raise RuntimeError("Gemini returned an empty embedding.")
    return result.embeddings[0].values

# Rebuild ChromaDB from the Markdown at startup. Colab storage is not required.
db = chromadb.PersistentClient(path=os.getenv("CHROMA_DB_PATH", "/tmp/bharatboard_chroma"))
try:
    db.delete_collection("indian_board_games")
except Exception:
    pass
collection = db.create_collection(name="indian_board_games")

for start in range(0, len(chunks), 8):
    batch = chunks[start:start + 8]
    collection.add(
        ids=[f"chunk_{i}" for i in range(start, start + len(batch))],
        documents=batch,
        embeddings=[embed(x) for x in batch],
        metadatas=[{"source": KB_FILE.name} for _ in batch]
    )
    time.sleep(0.15)

print(f"Indexed {collection.count()} knowledge chunks.")

def retrieve_context(question, top_k=5):
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[embed(question)],
        n_results=min(top_k, collection.count())
    )
    return result.get("documents", [[]])[0]

def rag_answer(question):
    context = retrieve_context(question)
    if not context:
        return "I couldn't find relevant information in the knowledge base."
    prompt = f"""
You are BharatBoard AI, an assistant about Indian traditional games and
popular board/card games. Answer using the knowledge base below.
Use clear beginner-friendly language. Include player count, equipment,
objective and rules when relevant. Mention regional/edition variations.
Do not invent unsupported facts. If the answer is unavailable, say so.
Do not claim every listed game originated in India.

KNOWLEDGE BASE:
{chr(10).join(context)}

USER QUESTION:
{question}
"""
    response = client.models.generate_content(model=LLM_MODEL, contents=prompt)
    return response.text or "Sorry, I couldn't generate an answer."

def chat(message, history):
    if not message or not message.strip():
        return "Please enter a question."
    try:
        return rag_answer(message.strip())
    except Exception as exc:
        print("Chat error:", exc)
        return "Sorry, something went wrong. Please try again."

if IMAGE_FILE.exists():
    encoded = base64.b64encode(IMAGE_FILE.read_bytes()).decode("utf-8")
    background_css = f"""
    background-image:
      linear-gradient(rgba(30,25,15,.15), rgba(30,25,15,.15)),
      url("data:image/webp;base64,{encoded}");
    """
else:
    background_css = "background: linear-gradient(135deg, #4a2d1a, #9a6737);"

CSS = f"""
.gradio-container {{
    {background_css}
    background-size: cover !important;
    background-position: center 20% !important;
    background-repeat: no-repeat !important;
    background-attachment: fixed !important;
    color: #56351e !important;
}}
#brand-header {{
    margin-top: 110px; margin-bottom: 35px; padding: 22px;
    text-align: center; background: rgba(38,65,43,.94);
    border: 2px solid #d9ad62; border-radius: 20px;
    box-shadow: 0 8px 25px rgba(0,0,0,.3);
}}
#main-title {{
    color: #fff1cf; font-size: 44px; font-weight: 800;
    letter-spacing: 1px; text-shadow: 2px 3px 5px rgba(0,0,0,.4);
}}
#subtitle {{ color: #f5d69b; font-size: 17px; line-height: 1.8; margin-top: 8px; }}
#section-heading {{
    color: white; font-size: 21px; font-weight: bold;
    text-shadow: 2px 2px 5px #36200f; margin-bottom: 12px;
}}
#chatbot {{
    background: rgba(255,248,230,.92) !important;
    border: 3px solid #a96b32 !important; border-radius: 22px !important;
    padding: 15px !important; box-shadow: 0 8px 25px rgba(70,40,15,.25);
    backdrop-filter: blur(5px);
}}
#chatbot > div {{ background: transparent !important; }}
#chatbot .message {{ border-radius: 15px !important; }}
.examples, .examples-holder {{ background: transparent !important; }}
.examples button, .examples-holder button {{
    background: rgba(255,244,220,.97) !important; color: #663b20 !important;
    border: 1px solid #bd874c !important; border-radius: 15px !important;
    font-weight: 600 !important; transition: .3s ease !important;
}}
.examples button:hover, .examples-holder button:hover {{
    background: #d99a50 !important; color: white !important;
    transform: translateY(-3px);
}}
textarea, input {{
    background: #fffaf0 !important; color: #56351e !important;
    border: 2px solid #c28b4c !important; border-radius: 12px !important;
}}
button.primary {{
    background: linear-gradient(135deg,#b75c22,#e69a35) !important;
    color: white !important; border-radius: 12px !important;
}}
#footer-text {{
    text-align: center; color: white; font-size: 14px;
    text-shadow: 2px 2px 5px black;
}}
@media (max-width: 768px) {{
    #brand-header {{ margin-top: 60px; padding: 16px; }}
    #main-title {{ font-size: 30px; }}
    #subtitle {{ font-size: 14px; }}
}}
"""

with gr.Blocks(
    title="BharatBoard AI",
    theme=gr.themes.Soft(primary_hue="orange", secondary_hue="amber", neutral_hue="stone"),
    css=CSS
) as demo:
    gr.HTML("""
    <div id="brand-header">
      <div id="main-title">🎲 BharatBoard AI</div>
      <div id="subtitle">Explore • Discover • Play<br>Discover the Heritage of Indian Board Games</div>
    </div>
    """)
    gr.HTML('<div id="section-heading">🎲 Ask anything about Indian board games</div>')
    gr.ChatInterface(
        fn=chat,
        chatbot=gr.Chatbot(height=450, elem_id="chatbot", type="messages"),
        examples=[
            "What is Pachisi?",
            "Explain the rules of Pallanguzhi.",
            "How is Aadu Puli Aattam played?",
            "Compare Pachisi and Chaupar.",
            "Which Indian board games involve strategy?",
            "How many players can play Carrom?",
            "Explain the special cards in UNO.",
            "What is the difference between Chess and Checkers?"
        ],
        textbox=gr.Textbox(placeholder="🎲 Ask about Indian board games...", lines=2)
    )
    gr.HTML("""
    <div id="footer-text"><hr><b>Powered by:</b> Gemini 2.5 Flash | ChromaDB | RAG
    <br><br>🪷 Preserving Traditional Indian Games with AI</div>
    """)

if __name__ == "__main__":
    demo.launch()
