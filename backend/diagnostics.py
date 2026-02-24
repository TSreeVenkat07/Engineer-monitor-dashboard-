
print("🔍 Diagnostic start …")
try:
    from backend.database import init_db, get_db_connection
    from backend.healer import HealingController
    from backend.registry import ModelRegistry
    from backend.train import train_model
    from backend.base_model import NeuralCollaborativeFiltering
    import torch
    
    print("✅ All imports successful.")
    
    print("📋 Testing DB connectivity …")
    db = get_db_connection()
    db.execute("SELECT 1")
    db.close()
    print("✅ DB connectivity confirmed.")
    
    print("🤖 Testing ModelRegistry …")
    active = ModelRegistry.get_active_version()
    print(f"✅ Active version: {active}")
    
    print("🩺 Testing HealingController init …")
    healer = HealingController()
    print("✅ Healer init successful.")
    
    print("✨ Diagnostics passed!")
except Exception as e:
    print(f"❌ Diagnostic failed: {e}")
    import traceback
    traceback.print_exc()
