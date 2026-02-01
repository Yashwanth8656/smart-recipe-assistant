from sentence_transformers import SentenceTransformer
import os

# Set longer timeout
os.environ['HTTPX_TIMEOUT'] = '300'

print("Downloading embedding model (this may take 2-3 minutes)...")
print("Model size: ~80MB")

try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("\n✅ Model downloaded successfully!")
    print("You can now run: python app.py")
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTry again or use a different network.")