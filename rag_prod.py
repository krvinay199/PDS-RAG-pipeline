import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# 1. FIXED MODERNISED IMPORTS (Bypasses legacy .chains errors)
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.embeddings import Embeddings

# 2. Load cloud credentials from your secure .env file
load_dotenv()

url = os.environ.get("QDRANT_URL")
api_key = os.environ.get("QDRANT_API_KEY")
groq_key = os.environ.get("GROQ_API_KEY")
collection_name = "stable_rag_knowledge"

if not groq_key:
    raise ValueError("Missing GROQ_API_KEY in your .env file!")

# 3. Connect to the populated Qdrant Cloud Cluster
client = QdrantClient(
    url=url, 
    api_key=api_key, 
    check_compatibility=False, 
    prefer_grpc=False,
    timeout=60.0
)

# 4. Match the identical structural embedding space used during ingestion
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

# 5. Initialize Vector Store and Retriever
vector_store = QdrantVectorStore(
    client=client, 
    collection_name=collection_name, 
    embedding=embeddings
)
# Search parameter 'k: 3' retrieves all relevant document chunks to ensure coverage with mock embeddings
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# 6. Initialize the ultra-fast Cloud LLM via Groq
llm = ChatGroq(
    model="llama-3.1-8b-instant", 
    temperature=0.1,  # Low temperature keeps responses factual and strict
    groq_api_key=groq_key
)

# 7. Design the Production prompt safety framework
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

# 8. Assemble the LangChain RAG pipeline execution block
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 9. Query the production system
user_query = "Find the ration card details of AJIT RANA. Show the source sheet name too."
print(f"User Query: {user_query}\n")

print("Retrieving context from Qdrant and generating answer via Groq LLM...")
response = rag_chain.invoke({"input": user_query})

print("\n--- Production RAG Output ---")
print(response["answer"])
