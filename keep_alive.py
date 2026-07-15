import os
from qdrant_client import QdrantClient

def main():
    # Load credentials from environment (GitHub Actions secrets or local environment)
    url = os.environ.get("QDRANT_URL")
    api_key = os.environ.get("QDRANT_API_KEY")
    
    if not url or not api_key:
        raise ValueError("Error: QDRANT_URL or QDRANT_API_KEY environment variables are missing!")
        
    print(f"Initiating keep-alive connection to Qdrant cluster...")
    
    client = QdrantClient(
        url=url,
        api_key=api_key,
        check_compatibility=False,
        prefer_grpc=False,
        timeout=30.0
    )
    
    # Retrieve collections list to register read/access activity
    response = client.get_collections()
    collections_names = [col.name for col in response.collections]
    
    print("Successfully authenticated and communicated with Qdrant Cloud!")
    print(f"Collections found: {collections_names}")

if __name__ == "__main__":
    main()
