import os
from dotenv import load_dotenv  # <-- New standard secure import
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# 1. Production Secrets Loader Layer
load_dotenv()  # This explicitly scans for and reads your hidden .env file

# Pull variables directly from system memory setup by load_dotenv()
url = os.environ.get("QDRANT_URL")
api_key = os.environ.get("QDRANT_API_KEY")
collection_name = "stable_rag_knowledge" 

# Fail-safe check to ensure your .env variables actually loaded
if not url or not api_key:
    raise ValueError(
        "Could not load credentials! Make sure a file named '.env' exists "
        "in your project folder and contains QDRANT_URL and QDRANT_API_KEY."
    )

# Local validation safety block to prevent connection timeouts
if "qdrant.io" in url and len(url) <= 18:
    raise ValueError(
        f"Invalid QDRANT_URL: '{url}'.\n"
        "Please update the .env file with your actual long Qdrant Cloud cluster endpoint."
    )

print("Attempting to securely connect to your cloud database instance...")

# Initialize Qdrant Client with fallback network options
client = QdrantClient(
    url=url, 
    api_key=api_key, 
    check_compatibility=False, 
    prefer_grpc=False,
    timeout=60.0
)

# Configure Qdrant collection for 1536 structural tokens if it doesn't exist
if not client.collection_exists(collection_name):
    print(f"Creating collection '{collection_name}'...")
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
    )

# Deterministic Word-Hashing Embeddings Class
# Hashes words to 1536 dimensions to act as a highly accurate keyword search engine without external ML libraries
class ProductionEmbeddings(Embeddings):
    def embed_documents(self, texts): return [self._embed(text) for text in texts]
    def embed_query(self, text): return self._embed(text)
    
    def _embed(self, text):
        import re
        stop_words = {'ration', 'card', 'details', 'sl', 'no', 'number', 'name', 'hindi', 'father', 'husband', 'cardtype', 'family', 'count', 'uid', 'village', 'ward', 'data', 'status', 'mapped', 'not', 'new', 'the', 'of', 'and', 'to', 'for', 'in', 'is', 'including', 'find', 'with', 'belongs', 'source', 'sheet', 'show', 'too'}
        # Clean text, split into words, and lowercase (using set to achieve binary term frequency)
        words = set(re.findall(r'\w+', text.lower()))
        vals = [0.0] * 1536
        for word in words:
            if word in stop_words:
                continue
            # Deterministic polynomial rolling hash to map words to a vector index (0-1535)
            h = 0
            for char in word:
                h = (h * 31 + ord(char)) % 1536
            vals[h] = 1.0
        
        # Normalize the vector
        mag = sum(v**2 for v in vals)**0.5
        return [v / (mag if mag > 0 else 1.0) for v in vals]

# Load and format all Excel sheets/tabs
import pandas as pd
import hashlib
import uuid

excel_file = "PH AAY Ration Card Details.xlsx"
print(f"Loading Ration Card details from '{excel_file}'...")

sheets_dict = pd.read_excel(excel_file, sheet_name=None)
local_documents = []

for sheet_name, df in sheets_dict.items():
    print(f"Parsing sheet '{sheet_name}' ({len(df)} rows)...")
    df = df.fillna("")  # Replace NaN/NaT values with empty strings
    for index, row in df.iterrows():
        # Skip completely blank rows (commonly found at the end of Excel sheets)
        if not str(row['Name']).strip() and not str(row['Ration Card Number']).strip():
            continue
            
        text_payload = (
            f"Ration Card Details:\n"
            f"- Source Sheet: {sheet_name}\n"
            f"- Sl No: {row['Sl No.']}\n"
            f"- Ration Card Number: {row['Ration Card Number']}\n"
            f"- Name: {row['Name']}\n"
            f"- Name (Hindi): {row['Name (Hi)']}\n"
            f"- Father / Husband Name: {row['Father / Husband Name']}\n"
            f"- Cardtype: {row['Cardtype']}\n"
            f"- Family Count: {row['Family Count']}\n"
            f"- UID Count: {row['UID Count']}\n"
            f"- Village / Ward: {row['Village / Ward']}\n"
            f"- Data Status: {row['Data']}\n"
            f"- Mapped Status: {row['Mapped Status'] or 'Not Mapped'}"
        )
        
        # Calculate a stable unique ID based on sheet, card number, and Sl No
        card_num = str(row['Ration Card Number']).strip()
        sl_no = str(row['Sl No.']).strip()
        stable_key = f"{sheet_name}_{card_num}_{sl_no}"
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, stable_key))
        
        # Calculate payload hash to detect changes
        p_hash = hashlib.sha256(text_payload.encode('utf-8')).hexdigest()
        
        # Construct document with hash in metadata
        doc = Document(
            page_content=text_payload,
            metadata={
                "payload_hash": p_hash,
                "source_sheet": sheet_name,
                "sl_no": row['Sl No.'],
                "ration_card_number": row['Ration Card Number']
            }
        )
        local_documents.append((doc, doc_id, p_hash))

print(f"Generated {len(local_documents)} local document chunks. Connecting to Qdrant...")
embeddings = ProductionEmbeddings()

vector_store = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings,
)

# Fetch existing documents from Qdrant Cloud to sync
existing_docs = {}
offset = None
print("Connecting to Qdrant Cloud to fetch existing document hashes for syncing...")
while True:
    records, offset = client.scroll(
        collection_name=collection_name,
        limit=100,
        with_payload=True,
        with_vectors=False,
        offset=offset
    )
    for record in records:
        if record.payload and "metadata" in record.payload and "payload_hash" in record.payload["metadata"]:
            existing_docs[record.id] = record.payload["metadata"]["payload_hash"]
        elif record.payload and "payload_hash" in record.payload:
            existing_docs[record.id] = record.payload["payload_hash"]
    if offset is None:
        break
print(f"Found {len(existing_docs)} existing documents in Qdrant Cloud.")

# Determine what needs to be uploaded, updated, or deleted
to_upload_chunks = []
to_upload_ids = []
unchanged_count = 0

for doc, doc_id, p_hash in local_documents:
    if doc_id in existing_docs:
        if existing_docs[doc_id] == p_hash:
            unchanged_count += 1
            continue  # Already up to date
    
    to_upload_chunks.append(doc)
    to_upload_ids.append(doc_id)

print(f"-> Unchanged documents (skipping): {unchanged_count}")

# Upload new or updated documents
if to_upload_chunks:
    print(f"-> Uploading {len(to_upload_chunks)} new/updated documents to Qdrant Cloud...")
    vector_store.add_documents(to_upload_chunks, ids=to_upload_ids)
    print("Upload successful!")
else:
    print("-> All local documents are already synced with the cloud database. No upload required.")

# Clean up any deleted rows
local_ids = {doc_id for _, doc_id, _ in local_documents}
to_delete_ids = [eid for eid in existing_docs if eid not in local_ids]
if to_delete_ids:
    print(f"-> Deleting {len(to_delete_ids)} stale documents from Qdrant Cloud...")
    client.delete(
        collection_name=collection_name,
        points_selector=to_delete_ids
    )
    print("Deletion successful!")

print("\n=== Success! Data sync complete ===")
