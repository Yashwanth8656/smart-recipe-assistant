from endee import Endee
import inspect

print("Discovering Endee API...")
print("\n" + "="*60)

# Check __init__ signature
print("Endee.__init__ signature:")
try:
    sig = inspect.signature(Endee.__init__)
    print(f"  {sig}")
except Exception as e:
    print(f"  Error: {e}")

# Check all methods
print("\nEndee methods:")
for name in dir(Endee):
    if not name.startswith('_'):
        print(f"  - {name}")

# Try to create instance with no args
print("\nTrying Endee() with no arguments...")
try:
    db = Endee()
    print("  ✓ Success!")
    print(f"  Type: {type(db)}")
    
    # Check what methods are available
    print("\n  Available methods:")
    for method in dir(db):
        if not method.startswith('_') and callable(getattr(db, method)):
            try:
                sig = inspect.signature(getattr(db, method))
                print(f"    {method}{sig}")
            except:
                print(f"    {method}(...)")
                
except Exception as e:
    print(f"  ✗ Failed: {e}")