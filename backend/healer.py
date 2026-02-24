"""
Healing Controller – monitors model health and triggers self-healing.
"""

import threading
import time

from backend.config import HEALTH_THRESHOLD
from backend.database import get_db_connection, HealingEvent, SystemMetric, engine
from backend.base_model import NeuralCollaborativeFiltering
from backend.registry import ModelRegistry
from backend.train import train_model


def _evaluate_model_performance() -> float:
    """
    Evaluate the active model against the latest database interactions.
    Calculates 1 - MSE.
    """
    import torch
    import torch.nn as nn
    from backend.data import get_dataloader_from_db
    from backend.database import Interaction

    active_info = ModelRegistry.get_active_version()
    if not active_info:
        return 0.0

    # Determine if we should evaluate against drifted data or normal data
    db = get_db_connection()
    try:
        has_drifted = db.query(Interaction).filter(Interaction.is_drifted == True).limit(1).first() is not None
    finally:
        db.close()

    try:
        model = ModelRegistry.load_version(active_info["version"])
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        dataloader = get_dataloader_from_db(drifted=has_drifted)
        if not dataloader:
            print("⚠️  No evaluation data available.")
            return active_info.get("health_score") or 0.0

        criterion = nn.MSELoss()
        total_loss = 0.0
        batches = 0
        with torch.no_grad():
            for user_ids, item_ids, ratings in dataloader:
                user_ids, item_ids, ratings = user_ids.to(device), item_ids.to(device), ratings.to(device)
                preds = model(user_ids, item_ids)
                total_loss += criterion(preds, ratings).item()
                batches += 1

        avg_loss = total_loss / max(batches, 1)
        score = max(0.01, 1.0 - avg_loss) # Never 0 unless absolute failure
        print(f"📊 Evaluated model v{active_info['version']} → Health: {score*100:.1f}%")
        return score
    except Exception as e:
        print(f"⚠️  Evaluation error: {e}")
        return active_info.get("health_score") or 0.1 # Return last known good score or small baseline


def _calculate_data_drift() -> float:
    """
    Statistical drift detection: compares normal vs drifted distributions.
    Returns a score between 0 and 1.
    """
    import pandas as pd
    from sqlalchemy import text

    db = get_db_connection()
    try:
        # Use execute().fetchall() and manual DataFrame for 100% stability across SA/Pandas versions
        res_normal = db.execute(text("SELECT rating FROM interactions WHERE is_drifted = 0")).fetchall()
        df_normal = pd.DataFrame(res_normal, columns=["rating"])

        res_drifted = db.execute(text("SELECT rating FROM interactions WHERE is_drifted = 1")).fetchall()
        df_drifted = pd.DataFrame(res_drifted, columns=["rating"])

        if df_drifted.empty:
            return 0.0

        mean_normal = df_normal["rating"].mean()
        mean_drifted = df_drifted["rating"].mean()

        diff = abs(mean_normal - mean_drifted)
        return min(1.0, diff / 1.0)
    except Exception as e:
        print(f"⚠️  Drift calculation error: {e}")
        return 0.0
    finally:
        db.close()


def _compute_health_score() -> float:
    """Trigger a real evaluation of model performance."""
    return _evaluate_model_performance()


class HealingController:
    """Orchestrates automated model healing cycles."""

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ── Single healing cycle ─────────────────────────────────────────────
    def run_healing_cycle(self) -> dict:
        """
        1. Calculate real health and drift scores.
        2. If healthy → no action
        3. If unhealthy → retrain on drifted data, evaluate, deploy or reject
        """
        current_score = _compute_health_score()
        drift_score = _calculate_data_drift()

        # Log scores to system_metrics
        db = get_db_connection()
        try:
            # Fetch last known metrics to avoid putting zeros
            last_metric = db.query(SystemMetric).order_by(SystemMetric.id.desc()).first()
            last_grad = last_metric.grad_norm if last_metric else 0.0
            last_lr = last_metric.current_lr if last_metric else 0.002

            db.add(SystemMetric(
                health_score=current_score,
                drift_score=drift_score,
                drift_detected=current_score < HEALTH_THRESHOLD,
                grad_norm=last_grad,
                current_lr=last_lr,
            ))
            db.commit()
        except Exception as e:
            print(f"⚠️  Metric logging error: {e}")
        finally:
            db.close()

        # ── Healthy? ─────────────────────────────────────────────────────
        if current_score >= HEALTH_THRESHOLD:
            return {
                "action": "none",
                "reason": "healthy",
                "score": current_score,
            }

        # ── Unhealthy → trigger healing ──────────────────────────────────
        db = get_db_connection()
        try:
            db.add(HealingEvent(
                event_type="healing_triggered",
                description=f"Score {current_score:.4f} below threshold {HEALTH_THRESHOLD}",
                old_score=current_score,
                action_taken="healing_initiated",
            ))
            db.commit()
        finally:
            db.close()

        print(f"🩺 Healing triggered — score {current_score:.4f} < {HEALTH_THRESHOLD}")

        # ── Retrain logic ────────────────────────────────────────────────
        # If no model exists yet, train on normal data. If a model exists but is unhealthy, train on drifted data.
        active_info = ModelRegistry.get_active_version()
        should_use_drifted = bool(active_info)

        result = train_model(drifted=should_use_drifted)
        new_score = max(0.0, 1.0 - result["final_val_loss"]) if result["final_val_loss"] is not None else 0.0

        # ── Evaluate: deploy or reject ───────────────────────────────────
        if new_score > current_score:
            # Load the freshly trained model and register it
            import torch
            model = NeuralCollaborativeFiltering()
            model.load_state_dict(
                torch.load(result["model_path"], map_location="cpu", weights_only=True)
            )
            model.eval()

            # Always deploy as a new version instead of overwriting
            new_version = ModelRegistry.save_version(model, {
                "health_score": new_score,
                "train_loss": result["train_losses"][-1] if result.get("train_losses") else None,
                "val_loss": result.get("final_val_loss"),
                "grad_norm": result["grad_norms"][-1] if result.get("grad_norms") else 0.0,
                "current_lr": result["lr_history"][-1] if result.get("lr_history") else 0.0,
            })
            
            ModelRegistry.set_active(new_version)

            db = get_db_connection()
            try:
                db.add(HealingEvent(
                    event_type="model_deployed",
                    description=f"New model v{new_version} deployed after healing",
                    old_score=current_score,
                    new_score=new_score,
                    new_version=new_version,
                    action_taken=f"Deployed v{new_version}",
                ))
                db.commit()
            finally:
                db.close()

            print(f"✅ Healed → deployed v{new_version} (score {current_score:.4f} → {new_score:.4f})")
            return {
                "action": "deployed",
                "old_score": current_score,
                "new_score": new_score,
                "version": new_version,
                "in_place": False
            }
        else:
            db = get_db_connection()
            try:
                db.add(HealingEvent(
                    event_type="healing_rejected",
                    description="New model underperformed current model",
                    old_score=current_score,
                    new_score=new_score,
                    action_taken="kept_current",
                ))
                db.commit()
            finally:
                db.close()

            print(f"❌ Healing rejected — new score {new_score:.4f} ≤ current {current_score:.4f}")
            return {
                "action": "rejected",
                "reason": "new model underperformed",
                "old_score": current_score,
                "new_score": new_score,
            }

    # ── Auto-healing background thread ───────────────────────────────────
    def start_auto_healing(self, interval_seconds: int = 60):
        """Start a background thread that runs healing cycles periodically."""
        if self._thread and self._thread.is_alive():
            return {"status": "already_running"}

        self._stop_event.clear()

        def _loop():
            while not self._stop_event.is_set():
                try:
                    report = self.run_healing_cycle()
                    print(f"🔄 Auto-heal cycle complete: {report.get('action')}")
                except Exception as e:
                    print(f"⚠️  Auto-heal error: {e}")
                    import traceback
                    traceback.print_exc()
                self._stop_event.wait(timeout=interval_seconds)

        self._thread = threading.Thread(target=_loop, daemon=True, name="auto-healer")
        self._thread.start()
        print(f"🚀 Auto-healing started (every {interval_seconds}s)")
        return {"status": "started", "interval_seconds": interval_seconds}

    def stop_auto_healing(self):
        """Signal the background healing thread to stop."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        print("🛑 Auto-healing stopped.")
        return {"status": "stopped"}
