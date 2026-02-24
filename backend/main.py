"""
FastAPI application – entrypoint for the Self-Healing Neural Recommendation System.
Phase 5: monitor, drift simulation, CORS for frontend dashboard.
"""

from contextlib import asynccontextmanager

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import random
import torch
from fastapi import FastAPI, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text

from backend.config import NUM_ITEMS, HEALTH_THRESHOLD
from backend.database import (
    init_db,
    get_db_connection,
    SystemMetric,
    HealingEvent,
)
from backend.data import seed_database
from backend.healer import HealingController
from backend.base_model import NeuralCollaborativeFiltering
from backend.registry import ModelRegistry
from backend.train import train_model


# ──────────────────────────── Globals ────────────────────────────────────
active_model: NeuralCollaborativeFiltering | None = None
healer = None
_is_training = False  # Track background training state


# ──────────────────────────── Lifespan ───────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialise DB & seed data.  Shutdown: stop auto-healer."""
    print("📋 Initialising database...")
    init_db()
    
    from backend.data import seed_database
    from backend.healer import HealingController
    from backend.registry import ModelRegistry
    from backend.base_model import NeuralCollaborativeFiltering
    
    global healer, active_model
    healer = HealingController()
    
    import threading
    def initial_setup():
        print("🌱 Seeding database in background...")
        from backend.data import seed_database
        seed_database(drifted=False)
        
        # Check if a model already exists. If not, train version 1 now.
        from backend.registry import ModelRegistry
        active_info = ModelRegistry.get_active_version()
        if not active_info:
            print("🤖 No active model found. Performing initial background training…")
            try:
                from backend.train import train_model
                from backend.base_model import NeuralCollaborativeFiltering
                import torch
                
                result = train_model(drifted=False)
                
                # Load and register the initial model
                initial_model = NeuralCollaborativeFiltering()
                initial_model.load_state_dict(torch.load(result["model_path"], weights_only=True))
                initial_model.eval()
                
                global active_model
                active_model = initial_model
                
                v1 = ModelRegistry.save_version(initial_model, {
                    "health_score": max(0.0, 1.0 - result["final_val_loss"]) if result["final_val_loss"] else None,
                    "train_loss": result["train_losses"][-1] if result.get("train_losses") else None,
                    "val_loss": result.get("final_val_loss"),
                    "grad_norm": result["grad_norms"][-1] if result.get("grad_norms") else 0.0,
                    "current_lr": result["lr_history"][-1] if result.get("lr_history") else 0.0,
                })
                ModelRegistry.set_active(v1)
                print(f"✅ Initial model v{v1} deployed.")
            except Exception as e:
                print(f"❌ Initial training failed: {e}")
                import traceback
                traceback.print_exc()

        # Automatically start healing loop on launch for full autonomy
        print("🚀 Auto-healing starting (100s interval)...")
        healer.start_auto_healing(interval_seconds=100)

    threading.Thread(target=initial_setup, daemon=True).start()
    
    print("✅ Lifespan startup sequence backgrounded.")
    yield
    print("🛑 Auto-healing stopping...")
    healer.stop_auto_healing()


app = FastAPI(
    title="Self-Healing Neural Recommendation System",
    version="5.0.0",
    lifespan=lifespan,
)

# CORS — explicit allow for frontend dev server to avoid "Failed to fetch"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


# ──────────────────────── Background Tasks ───────────────────────────────
async def background_train_task(drifted: bool = False, force_new: bool = False):
    """Background worker for training and model registration."""
    global _is_training, active_model
    try:
        _is_training = True
        result = await run_in_threadpool(train_model, drifted)

        # 1. Load the new model
        model = NeuralCollaborativeFiltering()
        model.load_state_dict(torch.load(result["model_path"], weights_only=True))
        model.eval()
        active_model = model

        # 2. Register version (Smart versioning)
        overwrite_ver = None
        if not force_new:
            active_info = ModelRegistry.get_active_version()
            if active_info:
                overwrite_ver = active_info["version"]

        version = ModelRegistry.save_version(model, {
            "health_score": max(0.01, 1.0 - result["final_val_loss"]) if result["final_val_loss"] else 0.5,
            "train_loss": result["train_losses"][-1] if result.get("train_losses") else None,
            "val_loss": result.get("final_val_loss"),
            "grad_norm": result["grad_norms"][-1] if result.get("grad_norms") else 0.0,
            "current_lr": result["lr_history"][-1] if result.get("lr_history") else 0.0,
        }, overwrite_version=overwrite_ver)

        if not overwrite_ver:
            ModelRegistry.set_active(version)
        
        print(f"✅ Background training complete: v{version} {'updated' if overwrite_ver else 'deployed'}.")

    except Exception as e:
        print(f"❌ Background training failed: {e}")
    finally:
        _is_training = False


# ──────────────────────── Training & Recommend ───────────────────────────
@app.post("/train")
async def train_endpoint():
    """Manual training is now disabled in favor of fully autonomous healing."""
    return {
        "status": "manual_disabled", 
        "message": "Manual training is disabled. The system is operating in Fully Autonomous mode and will retrain automatically when performance degradation is detected."
    }


@app.get("/recommend")
async def recommend(user_id: int = Query(..., ge=0)):
    """Return top-10 item recommendations for the given user."""
    if active_model is None:
        return {"error": "No model trained yet. POST /train first."}

    with torch.no_grad():
        user_tensor = torch.tensor([user_id] * NUM_ITEMS, dtype=torch.long)
        item_tensor = torch.arange(NUM_ITEMS, dtype=torch.long)
        scores = active_model(user_tensor, item_tensor)

    top_items = torch.topk(scores, k=10)
    recommendations = [
        {"item_id": int(idx), "score": round(float(score), 4)}
        for idx, score in zip(top_items.indices, top_items.values)
    ]
    return {"user_id": user_id, "recommendations": recommendations}


# ──────────────────────── Monitor Endpoints ──────────────────────────────
@app.get("/monitor/status")
async def monitor_status():
    """System health overview for the dashboard gauge."""
    db = get_db_connection()
    try:
        latest = (
            db.query(SystemMetric)
            .order_by(SystemMetric.id.desc())
            .first()
        )
        active = ModelRegistry.get_active_version()
        # If system metric didn't log gradients recently (like during a pure drift check), fallback to the active registry
        active_lr = active.get("current_lr", 0.0) if active else 0.0
        active_grad = active.get("grad_norm", 0.0) if active else 0.0

        return {
            "health_score": latest.health_score if latest else 0.0,
            "drift_score": latest.drift_score if latest else 0.0,
            "drift_detected": latest.drift_detected if latest else False,
            "grad_norm": latest.grad_norm if latest and latest.grad_norm > 0 else active_grad,
            "current_lr": latest.current_lr if latest and latest.current_lr > 0 else active_lr,
            "active_version": active.get("version") if active else None,
            "is_training": _is_training,
            "recorded_at": latest.recorded_at.isoformat() if latest and latest.recorded_at else None,
        }
    finally:
        db.close()


@app.get("/monitor/drift")
async def monitor_drift():
    """Check current drift state from latest system metrics."""
    db = get_db_connection()
    try:
        latest = (
            db.query(SystemMetric)
            .order_by(SystemMetric.id.desc())
            .first()
        )
        return {
            "drift_score": latest.drift_score if latest else 0.0,
            "drift_detected": latest.drift_detected if latest else False,
            "health_score": latest.health_score if latest else 0.0,
        }
    finally:
        db.close()


@app.post("/simulate/drift")
async def simulate_drift():
    """Seed drifted MovieLens data and calculate REAL drift metrics immediately."""
    from backend.data import seed_database
    from backend.healer import _compute_health_score, _calculate_data_drift
    from backend.config import HEALTH_THRESHOLD

    seed_database(drifted=True)

    db = get_db_connection()
    try:
        # Calculate real metrics immediately instead of faking them
        real_health = _compute_health_score()
        real_drift = _calculate_data_drift()

        # Record real drift detection in system_metrics
        db.add(SystemMetric(
            health_score=real_health,
            drift_score=real_drift,
            drift_detected=real_health < HEALTH_THRESHOLD,
            grad_norm=0.0,
            current_lr=0.0,
        ))
        db.add(HealingEvent(
            event_type="drift_simulated",
            description=f"Real data shift detected (Drift: {real_drift*100:.1f}%, Health: {real_health*100:.1f}%)",
            action_taken="drifted_data_seeded",
        ))
        db.commit()
    finally:
        db.close()

    return {"status": "drift_simulated", "message": "Real drifted data seeded and metrics calculated"}


# ──────────────────────── Healing Endpoints ──────────────────────────────
@app.post("/heal")
async def heal():
    """Run a single healing cycle and return the report."""
    report = await run_in_threadpool(healer.run_healing_cycle)

    if report.get("action") == "deployed":
        global active_model
        active_info = ModelRegistry.get_active_version()
        if active_info:
            active_model = ModelRegistry.load_version(active_info["version"])

    return report


@app.post("/heal/start")
async def heal_start(interval_seconds: int = 60):
    """Start the auto-healing background loop."""
    return healer.start_auto_healing(interval_seconds=interval_seconds)


@app.post("/heal/stop")
async def heal_stop():
    """Stop the auto-healing background loop."""
    return healer.stop_auto_healing()


# ──────────────────────── Registry Endpoints ─────────────────────────────
@app.get("/registry")
async def get_registry():
    """List all registered model versions."""
    return ModelRegistry.get_all_versions()


@app.post("/rollback")
async def rollback():
    """Roll back to the previous model version."""
    global active_model
    result = ModelRegistry.rollback()
    active_model = ModelRegistry.load_version(result["rolled_back_to"])
    return result


# ──────────────────────── Events & Metrics ───────────────────────────────
@app.get("/events")
async def get_events():
    """Return the last 50 healing events from PostgreSQL."""
    db = get_db_connection()
    try:
        rows = (
            db.query(HealingEvent)
            .order_by(HealingEvent.created_at.desc())
            .limit(50)
            .all()
        )
        return [
            {
                "id": e.id,
                "event_type": e.event_type,
                "description": e.description,
                "old_version": e.old_version,
                "new_version": e.new_version,
                "old_score": e.old_score,
                "new_score": e.new_score,
                "action_taken": e.action_taken,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in rows
        ]
    finally:
        db.close()


@app.get("/metrics/history")
async def metrics_history():
    """Return the last 50 system_metrics rows from PostgreSQL."""
    db = get_db_connection()
    try:
        rows = (
            db.query(SystemMetric)
            .order_by(SystemMetric.id.desc())
            .limit(50)
            .all()
        )
        return [
            {
                "id": m.id,
                "health_score": m.health_score,
                "drift_score": m.drift_score,
                "drift_detected": m.drift_detected,
                "grad_norm": m.grad_norm,
                "current_lr": m.current_lr,
                "recorded_at": m.recorded_at.isoformat() if m.recorded_at else None,
            }
            for m in rows
        ]
    finally:
        db.close()


@app.get("/health")
async def health_check():
    """Liveness / readiness probe for Railway."""
    db = get_db_connection()
    try:
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception:
        db_status = "disconnected"
    finally:
        db.close()

    return {"status": "ok", "db": db_status, "version": "v5"}
