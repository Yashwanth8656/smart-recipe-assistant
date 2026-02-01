from endee import Endee
from sentence_transformers import SentenceTransformer

print("="*60)
print("Testing Endee Integration")
print("="*60 + "\n")

# Test 1: Initialize Endee
print("1. Initializing Endee client...")
try:
    client = Endee()
    print("   ✓ Endee client created\n")
except Exception as e:
    print(f"   ✗ Failed: {e}\n")
    exit(1)

# Test 2: Create index
print("2. Creating Endee index...")
try:
    index = client.create_index(
        name="test_recipes",
        dimension=384,
        space_type="cosine"
    )
    print("   ✓ Index 'test_recipes' created\n")
except Exception as e:
    print(f"   ⚠️ Index might already exist: {e}")
    try:
        index = client.get_index("test_recipes")
        print("   ✓ Retrieved existing index\n")
    except Exception as e2:
        print(f"   ✗ Failed: {e2}\n")
        exit(1)

# Test 3: Create embeddings
print("3. Creating embeddings...")
encoder = SentenceTransformer('all-MiniLM-L6-v2')
text = "chocolate chip cookies recipe"
embedding = encoder.encode(text).tolist()
print(f"   ✓ Created {len(embedding)}-dimensional embedding\n")

# Test 4: Add to Endee
print("4. Adding data to Endee index...")
try:
    index.upsert(vectors=[{
        "id": "test1",
        "values": embedding,
        "metadata": {"name": "Chocolate Cookies", "cuisine": "American"}
    }])
    print("   ✓ Data added successfully\n")
except Exception as e:
    print(f"   ✗ Failed: {e}\n")
    exit(1)

# Test 5: Search
print("5. Searching Endee index...")
try:
    query_embedding = encoder.encode("cookie recipe").tolist()
    results = index.query(
        vector=query_embedding,
        top_k=1,
        include_metadata=True
    )
    print(f"   ✓ Search successful!")
    print(f"   Results: {results}\n")
except Exception as e:
    print(f"   ✗ Failed: {e}\n")
    exit(1)

# Test 6: Cleanup
print("6. Cleaning up...")
try:
    client.delete_index("test_recipes")
    print("   ✓ Test index deleted\n")
except Exception as e:
    print(f"   ⚠️ Cleanup warning: {e}\n")

print("="*60)
print("✅ All Endee tests passed!")
print("="*60)