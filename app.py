import os
import json
from http.server import SimpleHTTPRequestHandler, HTTPServer
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.embeddings import Embeddings

# 1. Load credentials from .env
load_dotenv()
url = os.environ.get("QDRANT_URL")
api_key = os.environ.get("QDRANT_API_KEY")
groq_key = os.environ.get("GROQ_API_KEY")
collection_name = "stable_rag_knowledge"

if not groq_key:
    raise ValueError("Missing GROQ_API_KEY in your .env file!")
if not url:
    raise ValueError("Missing QDRANT_URL in your .env file!")
if not api_key:
    raise ValueError("Missing QDRANT_API_KEY in your .env file!")

# 2. Connect to Qdrant Cloud
print("Connecting to Qdrant Cloud...")
client = QdrantClient(
    url=url, 
    api_key=api_key, 
    check_compatibility=False, 
    prefer_grpc=False,
    timeout=60.0
)

# 3. Same Production Embeddings Space
class ProductionEmbeddings(Embeddings):
    def embed_documents(self, texts): return [self._embed(text) for text in texts]
    def embed_query(self, text): return self._embed(text)
    
    def _embed(self, text):
        import re
        stop_words = {'ration', 'card', 'details', 'sl', 'no', 'number', 'name', 'hindi', 'father', 'husband', 'cardtype', 'family', 'count', 'uid', 'village', 'ward', 'data', 'status', 'mapped', 'not', 'new', 'the', 'of', 'and', 'to', 'for', 'in', 'is', 'including', 'find', 'with', 'belongs', 'source', 'sheet', 'show', 'too'}
        words = set(re.findall(r'\w+', text.lower()))
        vals = [0.0] * 1536
        for word in words:
            if word in stop_words:
                continue
            h = 0
            for char in word:
                h = (h * 31 + ord(char)) % 1536
            vals[h] = 1.0
        mag = sum(v**2 for v in vals)**0.5
        return [v / (mag if mag > 0 else 1.0) for v in vals]

embeddings = ProductionEmbeddings()
vector_store = QdrantVectorStore(
    client=client, 
    collection_name=collection_name, 
    embedding=embeddings
)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# 4. Initialize Llama-3.1 model via Groq
print("Initializing Groq Chat Model...")
llm = ChatGroq(
    model="llama-3.1-8b-instant", 
    temperature=0.1,
    groq_api_key=groq_key
)

# 5. Assemble Prompt and Chains
system_prompt = (
    "You are an enterprise operations assistant.\n"
    "Answer the user's question using ONLY the following pieces of retrieved context.\n"
    "If you do not know the answer or if it's not in the context, say exactly "
    "'I do not have access to that operational information.' Do not make things up.\n\n"
    "Context:\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 6. HTTP Server Handler to serve UI and API
class RAGRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        # Serve the index.html page at root "/" or "/index.html"
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            with open("index.html", "rb") as f:
                self.wfile.write(f.read())
        else:
            # Fallback to standard handler for other static resources if any
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/chat":
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            user_input = data.get("message", "")
            
            print(f"Received query: '{user_input}'")
            try:
                response = rag_chain.invoke({"input": user_input})
                answer = response.get("answer", "I do not have access to that operational information.")
            except Exception as e:
                print(f"Error during RAG processing: {e}")
                answer = f"Error during processing: {str(e)}"
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"answer": answer}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

def run(server_class=HTTPServer, handler_class=RAGRequestHandler, port=8000):
    server_address = ('', port)
    httpd = server_class(server_address, handler_class)
    print(f"\n=======================================================")
    print(f"RAG Assistant Web App is running successfully!")
    print(f"Please open your browser to: http://localhost:{port}/")
    print(f"=======================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    httpd.server_close()

if __name__ == '__main__':
    run()
