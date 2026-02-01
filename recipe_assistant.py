import os
import json
import pickle
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path
from sentence_transformers import SentenceTransformer
import google.generativeai as genai


class SimpleVectorDB:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.mkdir(exist_ok=True)
        self.vectors_file = self.db_path / "vectors.pkl"
        self.metadata_file = self.db_path / "metadata.pkl"
        
        if self.vectors_file.exists():
            with open(self.vectors_file, 'rb') as f:
                self.vectors = pickle.load(f)
            with open(self.metadata_file, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            self.vectors = {}
            self.metadata = {}
    
    def add(self, id: str, vector: List[float], metadata: Dict):
        self.vectors[id] = np.array(vector)
        self.metadata[id] = metadata
        self._save()
    
    def search(self, query_vector: List[float], top_k: int = 5) -> List[Dict]:
        if not self.vectors:
            return []
        
        query_vec = np.array(query_vector)
        
        results = []
        for id, vec in self.vectors.items():
            similarity = np.dot(query_vec, vec) / (np.linalg.norm(query_vec) * np.linalg.norm(vec))
            results.append({
                'id': id,
                'score': float(similarity),
                'metadata': self.metadata[id]
            })
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def _save(self):
        with open(self.vectors_file, 'wb') as f:
            pickle.dump(self.vectors, f)
        with open(self.metadata_file, 'wb') as f:
            pickle.dump(self.metadata, f)


class SmartRecipeAssistant:
    def __init__(self, db_path: str = "./recipe_db"):
        self.db = SimpleVectorDB(db_path)
        
        print("🔄 Loading local embedding model...")
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("⚠️ Warning: GEMINI_API_KEY not found in environment.")
        else:
            genai.configure(api_key=api_key)
            
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        print("✅ Assistant Ready")
    
    def add_recipe(self, recipe: Dict):
        text = (f"{recipe['name']}. {recipe['description']}. "
                f"Ingredients: {', '.join(recipe['ingredients'])}. "
                f"Cuisine: {recipe['cuisine']}.")
        
        embedding = self.encoder.encode(text).tolist()
        self.db.add(recipe['id'], embedding, recipe)
    
    def search_recipes(self, query: str, top_k: int = 5) -> List[Dict]:
        query_embedding = self.encoder.encode(query).tolist()
        return self.db.search(query_embedding, top_k)
    
    def get_ai_recommendation(self, user_query: str, available_ingredients: List[str], 
                            dietary_restrictions: List[str] = None) -> str:
        search_results = self.search_recipes(user_query, top_k=3)
        
        if not search_results:
            return "No recipes found in the database. Please add some recipes first!"
        
        context = "Here are matching recipes from our database:\n\n"
        for i, res in enumerate(search_results, 1):
            m = res['metadata']
            context += f"{i}. {m['name']}\n"
            context += f"   Ingredients: {', '.join(m['ingredients'])}\n"
            context += f"   Cook Time: {m['cook_time']} mins\n\n"
        
        prompt = f"""You are a helpful Chef. Based on these database recipes:

{context}

User Query: {user_query}
User has: {', '.join(available_ingredients)}
Dietary restrictions: {', '.join(dietary_restrictions) if dietary_restrictions else 'None'}

Provide a smart recommendation and substitution suggestions if needed. Keep it concise and friendly."""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            top_recipe = search_results[0]['metadata']['name']
            return f"I found {top_recipe} which matches your query! (AI unavailable: {str(e)})"


def load_sample_recipes():
    return [
        {
            "id": "r1",
            "name": "Mediterranean Chickpea Salad",
            "description": "Healthy salad with fresh vegetables",
            "ingredients": ["chickpeas", "cucumber", "lemon", "olive oil", "tomatoes", "feta"],
            "instructions": "Mix all ingredients in a bowl. Drizzle with olive oil and lemon.",
            "cuisine": "Mediterranean",
            "dietary_tags": ["vegetarian", "gluten-free"],
            "cook_time": 15,
            "difficulty": "easy"
        },
        {
            "id": "r2",
            "name": "Spaghetti Aglio e Olio",
            "description": "Simple garlic pasta",
            "ingredients": ["spaghetti", "garlic", "olive oil", "red pepper flakes", "parsley"],
            "instructions": "Cook pasta. Sauté garlic in oil. Toss pasta with garlic oil.",
            "cuisine": "Italian",
            "dietary_tags": ["vegetarian"],
            "cook_time": 20,
            "difficulty": "easy"
        },
        {
            "id": "r3",
            "name": "Quinoa Buddha Bowl",
            "description": "Nutritious vegan bowl",
            "ingredients": ["quinoa", "sweet potato", "chickpeas", "avocado", "tahini"],
            "instructions": "Cook quinoa. Roast sweet potato. Assemble bowl with tahini dressing.",
            "cuisine": "Modern",
            "dietary_tags": ["vegan", "gluten-free", "high-protein"],
            "cook_time": 45,
            "difficulty": "easy"
        },
        {
            "id": "r4",
            "name": "Thai Green Curry",
            "description": "Spicy coconut curry",
            "ingredients": ["coconut milk", "green curry paste", "tofu", "bamboo shoots", "thai basil"],
            "instructions": "Heat coconut milk. Add curry paste. Simmer with tofu and vegetables.",
            "cuisine": "Thai",
            "dietary_tags": ["vegan", "spicy"],
            "cook_time": 30,
            "difficulty": "medium"
        },
        {
            "id": "r5",
            "name": "Greek Lentil Soup",
            "description": "Hearty Mediterranean soup",
            "ingredients": ["red lentils", "tomatoes", "carrots", "onion", "lemon", "olive oil"],
            "instructions": "Sauté vegetables. Add lentils and water. Simmer until soft.",
            "cuisine": "Greek",
            "dietary_tags": ["vegan", "gluten-free", "high-protein"],
            "cook_time": 45,
            "difficulty": "easy"
        },
        {
            "id": "r6",
            "name": "Mexican Black Bean Tacos",
            "description": "Flavorful vegetarian tacos",
            "ingredients": ["black beans", "corn tortillas", "avocado", "lime", "cilantro", "cumin"],
            "instructions": "Season beans with cumin. Warm tortillas. Assemble with toppings.",
            "cuisine": "Mexican",
            "dietary_tags": ["vegan", "quick-meal"],
            "cook_time": 20,
            "difficulty": "easy"
        }
    ]