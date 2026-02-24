import { useState, useEffect, useCallback } from "react";
import {
    LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
    ResponsiveContainer, ReferenceLine,
} from "recharts";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

/* ═══════════════════════════════════ helpers ═══════════════════════════════ */

function Spinner() {
    return (
        <div className="flex items-center justify-center py-8">
            <div className="h-8 w-8 animate-spin rounded-full border-4 border-gray-700 border-t-indigo-500" />
        </div>
    );
}

function Toast({ message, type, onClose }) {
    if (!message) return null;
    const bg = type === "error" ? "bg-red-600/90" : "bg-emerald-600/90";
    return (
        <div className={`fixed top-6 right-6 z-50 ${bg} text-white px-5 py-3 rounded-xl shadow-2xl flex items-center gap-3 animate-fade-in`}>
            <span className="text-sm font-medium">{message}</span>
            <button onClick={onClose} className="text-white/70 hover:text-white text-lg leading-none">&times;</button>
        </div>
    );
}

function Badge({ label, color }) {
    const colors = {
        green: "bg-emerald-500/20 text-emerald-400 border-emerald-500/30",
        yellow: "bg-amber-500/20 text-amber-400 border-amber-500/30",
        red: "bg-red-500/20 text-red-400 border-red-500/30",
        blue: "bg-indigo-500/20 text-indigo-400 border-indigo-500/30",
        gray: "bg-gray-700/40 text-gray-400 border-gray-600/30",
    };
    return (
        <span className={`px-3 py-1 rounded-full text-xs font-semibold border ${colors[color] || colors.gray}`}>
            {label}
        </span>
    );
}

function Card({ title, children, className = "" }) {
    return (
        <div className={`bg-gray-900/60 backdrop-blur border border-gray-800 rounded-2xl p-6 ${className}`}>
            {title && <h2 className="text-lg font-bold text-gray-100 mb-4">{title}</h2>}
            {children}
        </div>
    );
}

async function api(path, opts = {}) {
    const res = await fetch(`${API}${path}`, {
        headers: { "Content-Type": "application/json" },
        ...opts,
    });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
}

/* ═══════════════════════════════ Health Gauge ══════════════════════════════ */

function HealthGauge({ score }) {
    const pct = Math.round((score || 0) * 100);
    const color = pct > 70 ? "#10b981" : pct >= 50 ? "#f59e0b" : "#ef4444";
    const circumference = 2 * Math.PI * 70;
    const offset = circumference - (pct / 100) * circumference;

    return (
        <div className="relative w-44 h-44">
            <svg viewBox="0 0 160 160" className="w-full h-full -rotate-90">
                <circle cx="80" cy="80" r="70" fill="none" stroke="#1f2937" strokeWidth="10" />
                <circle
                    cx="80" cy="80" r="70" fill="none"
                    stroke={color} strokeWidth="10" strokeLinecap="round"
                    strokeDasharray={circumference} strokeDashoffset={offset}
                    className="transition-all duration-700"
                />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
                <span className="text-3xl font-black" style={{ color }}>{pct}%</span>
                <span className="text-xs text-gray-500 mt-1">Health</span>
            </div>
        </div>
    );
}

/* ═══════════════════════════════ Main Dashboard ═══════════════════════════ */

export default function Dashboard() {
    /* ── state ──────────────────────────────────────────────────────────── */
    const [status, setStatus] = useState(null);
    const [metrics, setMetrics] = useState([]);
    const [drift, setDrift] = useState(null);
    const [events, setEvents] = useState([]);
    const [registry, setRegistry] = useState([]);

    const [loadingStatus, setLoadingStatus] = useState(true);
    const [loadingMetrics, setLoadingMetrics] = useState(true);
    const [loadingDrift, setLoadingDrift] = useState(true);
    const [loadingEvents, setLoadingEvents] = useState(true);
    const [loadingRegistry, setLoadingRegistry] = useState(true);

    const [autoHeal, setAutoHeal] = useState(false);
    const [forceNew, setForceNew] = useState(false);
    const [toast, setToast] = useState({ message: "", type: "" });

    const showToast = (message, type = "success") => {
        setToast({ message, type });
        setTimeout(() => setToast({ message: "", type: "" }), 4000);
    };

    /* ── fetchers ───────────────────────────────────────────────────────── */
    const fetchStatus = useCallback(async () => {
        try { setStatus(await api("/monitor/status")); }
        catch { /* silent */ }
        finally { setLoadingStatus(false); }
    }, []);

    const fetchMetrics = useCallback(async () => {
        try { setMetrics((await api("/metrics/history")).reverse()); }
        catch { /* silent */ }
        finally { setLoadingMetrics(false); }
    }, []);

    const fetchDrift = useCallback(async () => {
        try { setDrift(await api("/monitor/drift")); }
        catch { /* silent */ }
        finally { setLoadingDrift(false); }
    }, []);

    const fetchEvents = useCallback(async () => {
        try { setEvents(await api("/events")); }
        catch { /* silent */ }
        finally { setLoadingEvents(false); }
    }, []);

    const fetchRegistry = useCallback(async () => {
        try { setRegistry(await api("/registry")); }
        catch { /* silent */ }
        finally { setLoadingRegistry(false); }
    }, []);

    /* ── polling ────────────────────────────────────────────────────────── */
    /* ── High-Frequency Real-Time Polling ── */
    useEffect(() => {
        const refresh = () => {
            fetchStatus();
            fetchMetrics();
            fetchDrift();
            fetchEvents();
            fetchRegistry();
        };

        refresh(); // Immediate initial fetch

        // Polling every 2.5 seconds for a "live" feel
        const timer = setInterval(refresh, 2500);

        return () => clearInterval(timer);
    }, [fetchStatus, fetchMetrics, fetchDrift, fetchEvents, fetchRegistry]);

    /* ── actions ────────────────────────────────────────────────────────── */
    const handleTrain = async () => {
        try {
            const res = await api(`/train?force_new=${forceNew}`, { method: "POST" });
            if (res.status === "training_started") {
                showToast("Training initiated in background ✓");
                fetchStatus();
            } else {
                showToast(res.message || "Training request sent", "success");
            }
        } catch (e) { showToast(e.message, "error"); }
    };

    const handleSimulateDrift = async () => {
        try {
            await api("/simulate/drift", { method: "POST" });
            showToast("Drift simulated ✓");
            fetchDrift(); fetchStatus();
        } catch (e) { showToast(e.message, "error"); }
    };

    const handleCheckDrift = async () => {
        try {
            setDrift(await api("/monitor/drift"));
            showToast("Drift checked ✓");
        } catch (e) { showToast(e.message, "error"); }
    };

    const handleHeal = async () => {
        try {
            showToast("Healing cycle started…");
            const r = await api("/heal", { method: "POST" });
            showToast(`Healing: ${r.action} ✓`);
            fetchStatus(); fetchMetrics(); fetchEvents(); fetchRegistry();
        } catch (e) { showToast(e.message, "error"); }
    };

    const toggleAutoHeal = async () => {
        try {
            if (autoHeal) {
                await api("/heal/stop", { method: "POST" });
                setAutoHeal(false);
                showToast("Auto-heal stopped");
            } else {
                await api("/heal/start", { method: "POST" });
                setAutoHeal(true);
                showToast("Auto-heal started");
            }
        } catch (e) { showToast(e.message, "error"); }
    };

    const handleRollback = async () => {
        try {
            const r = await api("/rollback", { method: "POST" });
            showToast(`Rolled back to v${r.rolled_back_to} ✓`);
            fetchStatus(); fetchRegistry(); fetchEvents();
        } catch (e) { showToast(e.message, "error"); }
    };

    /* ── chart helper ───────────────────────────────────────────────────── */
    const MiniChart = ({ data, dataKey, color, title, refLine }) => (
        <Card title={title} className="flex-1 min-w-[280px]">
            {loadingMetrics ? <Spinner /> : (
                <ResponsiveContainer width="100%" height={200}>
                    <LineChart data={data}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                        <XAxis dataKey="id" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 10 }} />
                        <Tooltip
                            contentStyle={{ background: "#111827", border: "1px solid #374151", borderRadius: 12 }}
                            labelStyle={{ color: "#9ca3af" }}
                        />
                        <Line type="monotone" dataKey={dataKey} stroke={color} strokeWidth={2} dot={false} />
                        {refLine != null && (
                            <ReferenceLine y={refLine} stroke="#ef4444" strokeDasharray="6 4" label={{ value: "Threshold", fill: "#ef4444", fontSize: 10 }} />
                        )}
                    </LineChart>
                </ResponsiveContainer>
            )}
        </Card>
    );

    /* ═════════════════════════════════ RENDER ════════════════════════════ */
    return (
        <div className="min-h-screen bg-gray-950 text-white">
            <Toast message={toast.message} type={toast.type} onClose={() => setToast({ message: "", type: "" })} />

            {/* ── Header ─────────────────────────────────────────────────────── */}
            <header className="border-b border-gray-800 bg-gray-950/80 backdrop-blur sticky top-0 z-40">
                <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
                    <div className="flex items-center gap-3">
                        <div className="w-3 h-3 rounded-full bg-emerald-500 animate-pulse" />
                        <h1 className="text-xl font-bold tracking-tight">Neural RecSys <span className="text-indigo-400">Dashboard</span></h1>
                    </div>
                    <div className="flex items-center gap-6">
                        {status?.is_training && (
                            <div className="flex items-center gap-2 bg-indigo-500/20 px-3 py-1.5 rounded-lg border border-indigo-500/30">
                                <div className="w-2 h-2 rounded-full bg-indigo-400 animate-ping" />
                                <span className="text-xs font-bold text-indigo-400 uppercase tracking-wider">Autonomous Training in Progress</span>
                            </div>
                        )}
                        {!status?.is_training && (
                            <div className="flex items-center gap-2 bg-emerald-500/10 px-3 py-1.5 rounded-lg border border-emerald-500/20">
                                <span className="text-[10px] font-bold text-emerald-500 uppercase tracking-wider">System Fully Autonomous</span>
                            </div>
                        )}
                    </div>
                </div>
            </header>

            <main className="max-w-7xl mx-auto px-6 py-8 space-y-8">
                {/* ╔═══════════════════════ 1. SYSTEM HEALTH ═══════════════════╗ */}
                <Card>
                    {loadingStatus ? <Spinner /> : (
                        <div className="flex flex-wrap items-center gap-8">
                            <HealthGauge score={status?.health_score} />
                            <div className="space-y-3">
                                <div className="flex items-center gap-3">
                                    <span className="text-sm text-gray-400">Active Model</span>
                                    <Badge
                                        label={status?.active_version != null ? `v${status.active_version}` : "None"}
                                        color={status?.active_version != null ? "blue" : "gray"}
                                    />
                                </div>
                                <div className="flex items-center gap-3">
                                    <span className="text-sm text-gray-400">Grad Norm</span>
                                    <span className="text-sm font-mono text-gray-200">{status?.grad_norm?.toFixed(4) ?? "—"}</span>
                                </div>
                                <div className="flex items-center gap-3">
                                    <span className="text-sm text-gray-400">Learning Rate</span>
                                    <span className="text-sm font-mono text-gray-200">{status?.current_lr?.toFixed(6) ?? "—"}</span>
                                </div>
                                <div className="text-xs text-gray-600 mt-2">
                                    Last updated: {status?.recorded_at ? new Date(status.recorded_at).toLocaleString() : "—"}
                                </div>
                            </div>
                        </div>
                    )}
                </Card>

                {/* ╔═══════════════════════ 2. LIVE METRICS ════════════════════╗ */}
                <div className="flex flex-wrap gap-6">
                    <MiniChart data={metrics} dataKey="health_score" color="#10b981" title="Health Score" />
                    <MiniChart data={metrics} dataKey="grad_norm" color="#f59e0b" title="Gradient Norm" refLine={10} />
                    <MiniChart data={metrics} dataKey="current_lr" color="#8b5cf6" title="Learning Rate" />
                </div>

                {/* ╔═══════════════════════ 3. DRIFT MONITOR ═══════════════════╗ */}
                <Card title="Drift Monitor">
                    {loadingDrift ? <Spinner /> : (
                        <div className="space-y-5">
                            <div className="flex items-center gap-4">
                                <span className="text-sm text-gray-400 w-28">Drift Score</span>
                                <div className="flex-1 h-3 bg-gray-800 rounded-full overflow-hidden">
                                    <div
                                        className="h-full rounded-full transition-all duration-500"
                                        style={{
                                            width: `${Math.round((drift?.drift_score || 0) * 100)}%`,
                                            background: (drift?.drift_score || 0) > 0.5
                                                ? "linear-gradient(90deg, #f59e0b, #ef4444)"
                                                : "linear-gradient(90deg, #10b981, #059669)",
                                        }}
                                    />
                                </div>
                                <span className="text-sm font-mono text-gray-300 w-12 text-right">
                                    {((drift?.drift_score || 0) * 100).toFixed(0)}%
                                </span>
                            </div>
                            <div className="flex items-center gap-4">
                                <Badge
                                    label={drift?.drift_detected ? "DRIFT DETECTED" : "STABLE"}
                                    color={drift?.drift_detected ? "red" : "green"}
                                />
                            </div>
                            <div className="flex gap-3 pt-2">
                                <button
                                    onClick={handleSimulateDrift}
                                    className="bg-amber-600/20 hover:bg-amber-600/40 text-amber-400 border border-amber-600/30 text-sm font-semibold px-5 py-2 rounded-xl transition-all"
                                >
                                    Simulate Drift
                                </button>
                                <button
                                    onClick={handleCheckDrift}
                                    className="bg-gray-800 hover:bg-gray-700 text-gray-300 text-sm font-semibold px-5 py-2 rounded-xl transition-all"
                                >
                                    Check Drift
                                </button>
                            </div>
                        </div>
                    )}
                </Card>

                {/* ╔═══════════════════════ 4. HEALING CONTROL ═════════════════╗ */}
                <Card title="Healing Control Panel">
                    <div className="flex flex-wrap gap-3 mb-6">
                        <button
                            onClick={handleHeal}
                            className="bg-emerald-600/20 hover:bg-emerald-600/40 text-emerald-400 border border-emerald-600/30 text-sm font-semibold px-5 py-2.5 rounded-xl transition-all"
                        >
                            Run Healing Cycle
                        </button>
                        <button
                            onClick={toggleAutoHeal}
                            className={`text-sm font-semibold px-5 py-2.5 rounded-xl transition-all border ${autoHeal
                                ? "bg-red-600/20 hover:bg-red-600/40 text-red-400 border-red-600/30"
                                : "bg-indigo-600/20 hover:bg-indigo-600/40 text-indigo-400 border-indigo-600/30"
                                }`}
                        >
                            {autoHeal ? "Stop Auto-Heal" : "Start Auto-Heal"}
                        </button>
                        <button
                            onClick={handleRollback}
                            className="bg-gray-800 hover:bg-gray-700 text-gray-300 text-sm font-semibold px-5 py-2.5 rounded-xl transition-all"
                        >
                            Force Rollback
                        </button>
                    </div>

                    {/* Event log */}
                    <div className="bg-gray-950/60 border border-gray-800 rounded-xl max-h-64 overflow-y-auto">
                        <div className="px-4 py-2 border-b border-gray-800 sticky top-0 bg-gray-950/90 backdrop-blur">
                            <span className="text-xs font-bold text-gray-500 uppercase tracking-wider">Healing Events</span>
                        </div>
                        {loadingEvents ? <Spinner /> : events.length === 0 ? (
                            <p className="text-sm text-gray-600 p-4">No events yet</p>
                        ) : (
                            events.slice(0, 20).map((e, i) => (
                                <div key={e.id || i} className="px-4 py-3 border-b border-gray-800/50 flex items-center gap-3 hover:bg-gray-900/40">
                                    <Badge
                                        label={e.event_type}
                                        color={
                                            e.event_type === "model_deployed" ? "green" :
                                                e.event_type === "rollback" ? "yellow" :
                                                    e.event_type === "gradient_explosion" ? "red" :
                                                        e.event_type === "healing_triggered" ? "yellow" :
                                                            e.event_type === "healing_rejected" ? "red" : "gray"
                                        }
                                    />
                                    <span className="text-sm text-gray-300 flex-1 truncate">{e.description || e.action_taken}</span>
                                    <span className="text-xs text-gray-600 whitespace-nowrap">
                                        {e.created_at ? new Date(e.created_at).toLocaleTimeString() : ""}
                                    </span>
                                </div>
                            ))
                        )}
                    </div>
                </Card>

                {/* ╔═══════════════════════ 5. MODEL REGISTRY ══════════════════╗ */}
                <Card title="Model Registry">
                    {loadingRegistry ? <Spinner /> : registry.length === 0 ? (
                        <p className="text-sm text-gray-600">No models registered yet. Train a model first.</p>
                    ) : (
                        <div className="overflow-x-auto">
                            <table className="w-full text-sm">
                                <thead>
                                    <tr className="border-b border-gray-800 text-gray-500 text-xs uppercase tracking-wider">
                                        <th className="text-left py-3 px-4">Version</th>
                                        <th className="text-left py-3 px-4">Health Score</th>
                                        <th className="text-left py-3 px-4">Train Loss</th>
                                        <th className="text-left py-3 px-4">Val Loss</th>
                                        <th className="text-left py-3 px-4">Created At</th>
                                        <th className="text-left py-3 px-4">Status</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {registry.map((m) => (
                                        <tr key={m.version} className="border-b border-gray-800/50 hover:bg-gray-900/40 transition-colors">
                                            <td className="py-3 px-4 font-mono font-bold text-indigo-400">v{m.version}</td>
                                            <td className="py-3 px-4 font-mono">{m.health_score?.toFixed(4) ?? "—"}</td>
                                            <td className="py-3 px-4 font-mono">{m.train_loss?.toFixed(4) ?? "—"}</td>
                                            <td className="py-3 px-4 font-mono">{m.val_loss?.toFixed(4) ?? "—"}</td>
                                            <td className="py-3 px-4 text-gray-400">{m.created_at ? new Date(m.created_at).toLocaleString() : "—"}</td>
                                            <td className="py-3 px-4">
                                                {m.is_active ? <Badge label="Active" color="green" /> : <Badge label="Inactive" color="gray" />}
                                            </td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    )}
                </Card>
            </main>

            {/* ── Footer ─────────────────────────────────────────────────────── */}
            <footer className="border-t border-gray-800 mt-12">
                <div className="max-w-7xl mx-auto px-6 py-4 text-center text-xs text-gray-600">
                    Self-Healing Neural Recommendation System — Phase 5
                </div>
            </footer>
        </div>
    );
}
