
print("🔍 Specific Date Diagnostic start …")
try:
    from backend.database import get_db_connection, SystemMetric, Interaction, ModelRegistry as ModelRegistryRow
    from sqlalchemy import text
    import datetime
    
    db = get_db_connection()
    
    print("📋 Checking SystemMetric timestamps …")
    latest = db.query(SystemMetric).order_by(SystemMetric.id.desc()).first()
    if latest:
        print(f"Recorded at: {latest.recorded_at} (type: {type(latest.recorded_at)})")
        if latest.recorded_at and latest.recorded_at.tzinfo:
            print("⚠️ SystemMetric.recorded_at is AWARE")
        else:
            print("✅ SystemMetric.recorded_at is NAIVE")
            
    print("📋 Checking ModelRegistry timestamps …")
    mod = db.query(ModelRegistryRow).order_by(ModelRegistryRow.id.desc()).first()
    if mod:
        print(f"Created at: {mod.created_at} (type: {type(mod.created_at)})")
        if mod.created_at and mod.created_at.tzinfo:
            print("⚠️ ModelRegistry.created_at is AWARE")
        else:
            print("✅ ModelRegistry.created_at is NAIVE")

    print("📋 Testing comparison with naive now …")
    now = datetime.datetime.now()
    if latest and latest.recorded_at:
        try:
            is_recent = latest.recorded_at > now
            print(f"✅ Comparison successful: {is_recent}")
        except TypeError as e:
            print(f"❌ Comparison failed: {e}")
            
    db.close()
    print("✨ Diagnostics complete!")
except Exception as e:
    print(f"❌ Diagnostic script error: {e}")
    import traceback
    traceback.print_exc()
