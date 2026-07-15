# PDS RAG Pipeline

[![Qdrant Cloud Keep Alive](https://github.com/krvinay199/PDS-RAG-pipeline/actions/workflows/keep_alive.yml/badge.svg)](https://github.com/krvinay199/PDS-RAG-pipeline/actions/workflows/keep_alive.yml)

PDS RAG Pipeline is an enterprise Retrieval-Augmented Generation (RAG) system built to query Ration Card details securely. The system reads multi-sheet Excel files containing private beneficiary information, synchronizes them with **Qdrant Cloud Vector Database**, and allows users to chat and search policies/records using the ultra-fast **Llama 3.1 model via Groq API**.

---

## ✦ System Architecture

```mermaid
graph TD
    A[PH AAY Ration Card Details.xlsx] -->|1. Load & Clean| B[ingest_prod.py]
    B -->|2. Custom Word-Hashing| C[1536-Dim Hashed Vectors]
    C -->|3. Smart Delta Sync| D[(Qdrant Cloud Vector DB)]
    
    E[Web Browser: Port 8000] -->|4. Chat Query| F[app.py Web Server]
    F -->|5. Vector Search| D
    D -->|6. Retrieve Top 3 Matches| F
    F -->|7. Factual Augmentation| G[Groq Cloud: Llama 3.1]
    G -->|8. Precise Answer| E
```

---

## ✦ Key Features

* **High-Efficiency Word-Hashing Embeddings**: Uses a zero-dependency, platform-independent word hashing algorithm mapping to 1536-dimensions. This acts as a highly accurate, zero-cost search index without needing large ML libraries (like `sentence-transformers`) on your local machine.
* **Smart Delta Sync (Differential Upload)**: The ingestion pipeline generates stable UUIDs for each row. It checks Qdrant Cloud to compare SHA-256 hashes of text content and only uploads new/updated rows, and automatically deletes removed rows from the cloud.
* **Modern Chat UI**: Contains a premium Dark Theme responsive webpage equipped with glassmorphism layouts, interactive query cards, typing indicators, and smooth animations.

---

## ✦ Prerequisites

Make sure you have the following installed on your machine:
* **Python 3.9+** (Tested on Python 3.14)
* **Pip** (Python package installer)

---

## ✦ Installation & Setup

### 1. Install Dependencies
Run the following exact command in your terminal to install all required libraries:

```bash
/opt/homebrew/bin/python3.14 -m pip install langchain-qdrant qdrant-client langchain-core langchain-groq langchain-classic python-dotenv pandas openpyxl --break-system-packages
```

*(Note: Remove `--break-system-packages` if you are running inside a virtual environment.)*

---

### 2. Configure Environment Variables
Create a file named `.env` in the root folder of the project:

```bash
touch .env
```

Open `.env` in your editor and add your credentials:

```env
GROQ_API_KEY="your-groq-api-key-here"
QDRANT_URL="https://your-cluster-id.gcp.qdrant.io"
QDRANT_API_KEY="your-qdrant-database-api-key"
```

*(Note: Do NOT commit this file to Git. It is automatically ignored by the `.gitignore` setup.)*

---

## ✦ How to Run

The pipeline consists of three main operational scripts:

### A. Automatic Ingestion & Web App Launch (Recommended)
Run the automated shell script to sync data and restart the web server in one step:

```bash
./run.sh
```
*Once successful, open your browser and navigate to:* **[http://localhost:8000/](http://localhost:8000/)**

---

### B. Individual Script Execution

#### 1. Ingest Data (Sync Excel Sheet)
Parses all sheets (`PH AAY`, `PH AAY Green`, and `Green `) in the spreadsheet, filters blank rows, and synchronizes them with your Qdrant cluster:
```bash
/opt/homebrew/bin/python3.14 ingest_prod.py
```

#### 2. Run Command-Line RAG Query
Executes a test query from the command line to check retrieval correctness:
```bash
/opt/homebrew/bin/python3.14 rag_prod.py
```

#### 3. Run Web App Server
Launches the local HTTP server to host the interactive chat application:
```bash
/opt/homebrew/bin/python3.14 app.py
```

---

## ✦ Folder Structure

```
├── PH AAY Ration Card Details.xlsx  # Private beneficiary spreadsheet (Ignored by Git)
├── .env                             # Local credentials file (Ignored by Git)
├── .gitignore                       # File exclusion list for Git
├── ingest_prod.py                   # Data cleaning, hashing, and delta-sync script
├── rag_prod.py                      # Command-line testing query pipeline script
├── app.py                           # Web server API endpoint & Static server
├── index.html                       # Frontend Chat User Interface
└── run.sh                           # Update and Start automation script
```
