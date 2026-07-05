#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "================================================="
echo "   RAG Assistant: Update and Start Pipeline"
echo "================================================="

echo -e "\n[Step 1/2] Ingesting Excel data to Qdrant Cloud..."
/opt/homebrew/bin/python3.14 ingest_prod.py

echo -e "\n[Step 2/2] Cleaning up any old web server instances..."
# Find and kill any process listening on port 8000 (bind address)
PORT_PID=$(lsof -t -i:8000 || true)
if [ -n "$PORT_PID" ]; then
    echo "Killing process(es) $PORT_PID listening on port 8000..."
    kill -9 $PORT_PID 2>/dev/null || true
    sleep 1
fi

echo -e "\nStarting Web Server..."
echo "👉 Open your browser to: http://localhost:8000/"
echo "Press Ctrl+C to terminate the server."
echo "================================================="

/opt/homebrew/bin/python3.14 app.py
