from endee import Endee

db = Endee("./test_db")

print("Available Endee methods:")
print([method for method in dir(db) if not method.startswith('_')])