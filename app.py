import os
from recipe_assistant import SmartRecipeAssistant, load_sample_recipes

def main():
    if not os.environ.get("GEMINI_API_KEY"):
        print("❌ Error: GEMINI_API_KEY not set.")
        print("Get one free at: https://aistudio.google.com/app/apikey")
        print("Then run: set GEMINI_API_KEY=your-key-here")
        return

    assistant = SmartRecipeAssistant()
    
    print("\n🔄 Loading recipes into database...")
    recipes = load_sample_recipes()
    for r in recipes:
        assistant.add_recipe(r)
        print(f"  Added: {r['name']}")
    print(f"\n✓ Loaded {len(recipes)} recipes")
    
    while True:
        print("\n" + "="*60)
        print("🍳 SMART RECIPE ASSISTANT")
        print("="*60)
        print("1. Search Recipes")
        print("2. Get AI Recommendation")
        print("3. View All Recipes")
        print("4. Exit")
        print("="*60)
        
        choice = input("\nSelect (1-4): ").strip()
        
        if choice == "1":
            q = input("\nSearch for: ")
            results = assistant.search_recipes(q, top_k=3)
            
            if results:
                print(f"\n🔍 Found {len(results)} recipes:")
                for i, r in enumerate(results, 1):
                    m = r.get('metadata', {})
                    score = r.get('score', 0)
                    print(f"\n{i}. {m.get('name', 'Unknown')} (Match: {score:.2f})")
                    print(f"   {m.get('description', '')}")
                    print(f"   Ingredients: {', '.join(m.get('ingredients', [])[:4])}...")
                    print(f"   Time: {m.get('cook_time')} mins | Difficulty: {m.get('difficulty')}")
            else:
                print("\n❌ No recipes found.")
        
        elif choice == "2":
            q = input("\nWhat do you want to cook? ")
            ing = input("What ingredients do you have? (comma-separated): ")
            ing_list = [i.strip() for i in ing.split(",")]
            
            restrictions = input("Any dietary restrictions? (or press Enter): ").strip()
            restrictions_list = [r.strip() for r in restrictions.split(",")] if restrictions else []
            
            print("\n🤖 Generating personalized recommendation...\n")
            print("-" * 60)
            recommendation = assistant.get_ai_recommendation(q, ing_list, restrictions_list)
            print(recommendation)
            print("-" * 60)
            
        elif choice == "3":
            all_recipes = load_sample_recipes()
            print("\n📖 All Available Recipes:")
            for i, r in enumerate(all_recipes, 1):
                print(f"\n{i}. {r['name']} ({r['cuisine']})")
                print(f"   {r['description']}")
                print(f"   Cook Time: {r['cook_time']} mins | Difficulty: {r['difficulty']}")
                print(f"   Tags: {', '.join(r['dietary_tags'])}")
            
        elif choice == "4":
            print("\n👋 Thanks for using Smart Recipe Assistant!")
            break
        
        else:
            print("\n❌ Invalid option. Please select 1-4.")

if __name__ == "__main__":
    main()