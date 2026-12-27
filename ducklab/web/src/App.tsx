import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  Brain,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FlaskConical,
  Gauge,
  LayoutDashboard,
  Radio,
  Play,
  RotateCcw,
} from "lucide-react";
import { Badge } from "./components/ui/badge";
import { Button } from "./components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "./components/ui/card";
import { MetricCard } from "./components/MetricCard";
import { MetricChart } from "./components/MetricChart";
import { getJson, postJson, type RunInfo } from "./lib/api";
import { fmtMetric, statusTone } from "./lib/utils";

const PAGES = [
  { id: "launcher", label: "Training Launcher", icon: Play },
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "live", label: "Live Training", icon: Radio },
  { id: "learning", label: "Learning Analytics", icon: BarChart3 },
  { id: "physical", label: "Physical Intelligence", icon: Activity },
  { id: "recovery", label: "Recovery Intelligence", icon: RotateCcw },
  { id: "laziness", label: "Artificial Laziness", icon: Brain },
  { id: "hardware", label: "Hardware Monitor", icon: Cpu },
  { id: "experiments", label: "Research Experiments", icon: FlaskConical },
] as const;

type PageId = (typeof PAGES)[number]["id"];

export default function App() {
  const [page, setPage] = useState<PageId>("launcher");
  const [collapsed, setCollapsed] = useState(false);
  const [runs, setRuns] = useState<RunInfo[]>([]);
  const [runId, setRunId] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getJson<{ runs: RunInfo[] }>("/api/catalog")
      .then((data) => {
        setRuns(data.runs);
        if (!runId && data.runs[0]) setRunId(data.runs[0].id);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  return (
    <div className="flex min-h-screen bg-[#090b0f] text-zinc-100">
      <aside className={`${collapsed ? "w-16" : "w-64"} border-r border-zinc-800 bg-[#0d1117] transition-all`}>
        <div className="flex items-center justify-between px-3 py-4">
          {!collapsed && (
            <div>
              <div className="text-xs tracking-[0.2em] text-teal-300">DUCKLAB</div>
              <div className="text-sm text-zinc-400">Research intelligence</div>
            </div>
          )}
          <Button variant="ghost" size="icon" onClick={() => setCollapsed((v) => !v)}>
            {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          </Button>
        </div>
        <nav className="space-y-1 px-2">
          {PAGES.map((item) => {
            const Icon = item.icon;
            const active = page === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setPage(item.id)}
                className={`flex w-full items-center gap-3 rounded-md px-2 py-2 text-left text-sm ${
                  active ? "bg-teal-400/10 text-teal-200" : "text-zinc-400 hover:bg-white/5"
                }`}
              >
                <Icon size={16} />
                {!collapsed && item.label}
              </button>
            );
          })}
        </nav>
      </aside>
      <main className="flex-1 overflow-auto">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-6 py-4">
          <div>
            <h1 className="text-lg font-semibold">{PAGES.find((p) => p.id === page)?.label}</h1>
            <p className="text-xs text-zinc-500">Local analytics. Missing measurements stay unavailable.</p>
          </div>
          <div className="flex items-center gap-2">
            <Gauge size={14} className="text-zinc-500" />
            <select
              className="max-w-xl rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-sm"
              value={runId}
              onChange={(e) => setRunId(e.target.value)}
            >
              {runs.map((run) => (
                <option key={run.id} value={run.id}>
                  {run.name}
                </option>
              ))}
            </select>
          </div>
        </header>
        <div className="p-6">
          {error && <div className="mb-4 rounded-md border border-rose-900 bg-rose-950/40 p-3 text-sm">{error}</div>}
          {page === "launcher" && <LauncherPage />}
          {page === "overview" && <OverviewPage runId={runId} />}
          {page === "live" && <LivePage runId={runId} />}
          {page === "learning" && <LearningPage runId={runId} runs={runs} />}
          {page === "physical" && <PhysicalPage runId={runId} />}
          {page === "recovery" && <RecoveryPage runId={runId} />}
          {page === "laziness" && <LazinessPage runId={runId} />}
          {page === "hardware" && <HardwarePage runId={runId} />}
          {page === "experiments" && <ExperimentsPage runs={runs} />}
        </div>
      </main>
    </div>
  );
}

function LauncherPage() {
  const [numEnvs, setNumEnvs] = useState("32");
  const [displayEnvs, setDisplayEnvs] = useState("12");
  const [maxIterations, setMaxIterations] = useState("10000");
  const [episodeLength, setEpisodeLength] = useState("6");
  const [recoveryTimeout, setRecoveryTimeout] = useState("8");
  const [experiment, setExperiment] = useState("B");
  const [task, setTask] = useState("standup");
  const [resumePath, setResumePath] = useState("");
  const [live, setLive] = useState(true);
  const [status, setStatus] = useState<any>(null);
  const [check, setCheck] = useState<any>(null);
  const [message, setMessage] = useState<string | null>(null);

  const payload = () => ({
    num_envs: Number(numEnvs),
    display_envs: Number(displayEnvs),
    max_iterations: Number(maxIterations),
    episode_length_s: Number(episodeLength),
    recovery_timeout_s: Number(recoveryTimeout),
    experiment,
    task,
    live,
    seed: 0,
    resume: resumePath.trim() || null,
  });

  const clientErrors = () => {
    const body = payload();
    const errors: string[] = [];
    if (!Number.isFinite(body.num_envs) || body.num_envs < 1) errors.push("Training ducks must be a number >= 1.");
    if (!Number.isFinite(body.display_envs) || body.display_envs < 1) errors.push("Visible ducks must be a number >= 1.");
    if (!Number.isFinite(body.max_iterations) || body.max_iterations < 1) errors.push("Maximum iterations must be a number >= 1.");
    if (!Number.isFinite(body.episode_length_s) || body.episode_length_s <= 0) errors.push("Episode duration must be > 0.");
    if (!Number.isFinite(body.recovery_timeout_s) || body.recovery_timeout_s <= 0) errors.push("Recovery timeout must be > 0.");
    return errors;
  };

  usePoll(() => {
    getJson("/api/train/status").then(setStatus).catch(() => undefined);
  }, []);

  const validate = async () => {
    const local = clientErrors();
    if (local.length) {
      setCheck({ ok: false, errors: local, warnings: [] });
      setMessage(local.join(" "));
      return { ok: false, errors: local, warnings: [] };
    }
    const result = await postJson<any>("/api/train/validate", payload());
    setCheck(result);
    return result;
  };

  const start = async (resume: boolean) => {
    setMessage(null);
    try {
      const local = clientErrors();
      if (local.length) {
        setCheck({ ok: false, errors: local, warnings: [] });
        setMessage(local.join(" "));
        return;
      }
      const body = payload();
      if (resume && !body.resume) {
        setMessage("Choose a checkpoint path before resume.");
        return;
      }
      if (!resume) body.resume = null;
      const preview = await postJson<any>("/api/train/validate", body);
      setCheck(preview);
      if (!preview.ok) {
        setMessage((preview.errors || []).join(" "));
        return;
      }
      if ((preview.warnings || []).length && !window.confirm(preview.warnings.join("\n") + "\n\nLaunch anyway?")) {
        return;
      }
      const result = await postJson<any>("/api/train/start", body);
      setStatus(result.status);
      setMessage(resume ? "Resume requested on the real trainer." : "Training started on the real pipeline.");
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    }
  };

  const stop = async () => {
    try {
      const result = await postJson<any>("/api/train/stop");
      setStatus(result.status);
      setMessage("Stop requested. The trainer saves a checkpoint on SIGINT.");
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    }
  };

  const pause = async () => {
    try {
      const result = await postJson<any>("/api/train/pause");
      setStatus(result.status);
      setMessage("Training paused. The viewer stays live.");
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    }
  };

  const resumePaused = async () => {
    try {
      if (status?.status === "paused" || status?.running) {
        const result = await postJson<any>("/api/train/resume");
        setStatus(result.status);
        setMessage("Paused training resumed.");
        return;
      }
      await start(true);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : String(err));
    }
  };

  const hw = status?.hardware;
  const gpu = hw?.gpu || {};
  const liveSnap = status?.live;
  const phys = liveSnap?.physical || {};
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Launch real PPO training</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          <NumberField label="Training ducks" value={numEnvs} onChange={setNumEnvs} />
          <NumberField label="Visible ducks" value={displayEnvs} onChange={setDisplayEnvs} />
          <NumberField label="Maximum iterations" value={maxIterations} onChange={setMaxIterations} />
          <NumberField label="Episode duration (s)" value={episodeLength} onChange={setEpisodeLength} />
          <NumberField label="Recovery timeout (s)" value={recoveryTimeout} onChange={setRecoveryTimeout} />
          <label className="text-sm text-zinc-400">
            Experiment
            <select className="mt-1 w-full rounded-md border border-zinc-700 bg-zinc-950 px-2 py-2" value={experiment} onChange={(e) => setExperiment(e.target.value)}>
              {["A", "B", "C", "D", "E"].map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
          <label className="text-sm text-zinc-400">
            Task
            <select className="mt-1 w-full rounded-md border border-zinc-700 bg-zinc-950 px-2 py-2" value={task} onChange={(e) => setTask(e.target.value)}>
              <option value="standup">standup</option>
              <option value="velstand">velstand</option>
            </select>
          </label>
          <label className="text-sm text-zinc-400 md:col-span-2">
            Resume checkpoint
            <input
              className="mt-1 w-full rounded-md border border-zinc-700 bg-zinc-950 px-2 py-2"
              value={resumePath}
              onChange={(e) => setResumePath(e.target.value)}
              placeholder="logs/rsl_rl/rb_B_standup/.../model_250.pt"
            />
          </label>
          <label className="flex items-center gap-2 text-sm text-zinc-300">
            <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} />
            Open native MuJoCo viewer
          </label>
        </CardContent>
      </Card>
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => validate().catch((err) => setMessage(String(err)))}>Validate</Button>
        <Button onClick={() => start(false)}>Start</Button>
        <Button variant="outline" onClick={pause}>
          Pause
        </Button>
        <Button variant="outline" onClick={resumePaused}>
          Resume
        </Button>
        <Button variant="outline" onClick={stop}>
          Stop
        </Button>
      </div>
      {message && <div className="rounded-md border border-zinc-700 p-3 text-sm text-zinc-300">{message}</div>}
      {check && (
        <Card>
          <CardHeader>
            <CardTitle>Validation</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-sm">
            <div>Estimated VRAM: {check.vram?.estimate_mb?.toFixed?.(0) ?? "unavailable"} MiB</div>
            <div>Free VRAM: {check.vram?.free_mb?.toFixed?.(0) ?? "unavailable"} MiB</div>
            {(check.errors || []).map((e: string) => (
              <div key={e} className="text-rose-300">
                {e}
              </div>
            ))}
            {(check.warnings || []).map((w: string) => (
              <div key={w} className="text-amber-300">
                {w}
              </div>
            ))}
          </CardContent>
        </Card>
      )}
      <div className="grid gap-3 md:grid-cols-3">
        <MetricCard label="GPU utilization" metric={gpu.utilization} />
        <MetricCard label="VRAM used" metric={gpu.memory_used_mb} />
        <MetricCard label="VRAM total" metric={gpu.memory_total_mb} />
        <MetricCard label="Launcher status" metric={{ value: status?.lifecycle?.status ?? status?.status ?? "unavailable", status: status ? "ok" : "unavailable" }} />
        <MetricCard label="Termination reason" metric={{ value: status?.crash_reason ?? status?.lifecycle?.reason ?? null, status: status?.crash_reason || status?.lifecycle?.reason ? "ok" : "unavailable", reason: "no termination reason recorded" }} />
        <MetricCard label="Launcher PID" metric={{ value: status?.pid ?? null, status: status?.pid ? "ok" : "unavailable", reason: "no launcher-owned process" }} />
        <MetricCard label="Iteration" metric={{ value: liveSnap?.iteration ?? null, status: liveSnap?.iteration != null ? "ok" : "unavailable", reason: "no live DuckLab snapshot yet" }} />
        <MetricCard label="FPS" metric={{ value: liveSnap?.fps ?? null, status: liveSnap?.fps != null ? "ok" : "unavailable", reason: "no live DuckLab snapshot yet" }} />
        <MetricCard label="Standing fraction" metric={{ value: phys.standing_frac ?? phys.instantaneous_standing_fraction ?? null, status: phys.standing_frac != null || phys.instantaneous_standing_fraction != null ? "ok" : "unavailable", reason: "no live physical snapshot yet" }} />
        <MetricCard label="Height" metric={{ value: phys.height_mean ?? null, status: phys.height_mean != null ? "ok" : "unavailable", unit: "m", reason: "no live physical snapshot yet" }} />
        <MetricCard label="Tilt" metric={{ value: phys.tilt_mean_deg ?? null, status: phys.tilt_mean_deg != null ? "ok" : "unavailable", unit: "deg", reason: "no live physical snapshot yet" }} />
        <MetricCard label="Recoveries" metric={{ value: phys.recovery_events ?? phys.genuine_recoveries ?? null, status: phys.recovery_events != null || phys.genuine_recoveries != null ? "ok" : "unavailable", reason: "no live physical snapshot yet" }} />
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Live training statistics</CardTitle>
        </CardHeader>
        <CardContent>
          <pre className="max-h-80 overflow-auto whitespace-pre-wrap text-xs text-zinc-400">{status?.log_tail || "No launcher log yet. Existing external training jobs are left untouched."}</pre>
        </CardContent>
      </Card>
    </div>
  );
}

function NumberField({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  return (
    <label className="text-sm text-zinc-400">
      {label}
      <input
        type="number"
        className="mt-1 w-full rounded-md border border-zinc-700 bg-zinc-950 px-2 py-2 text-zinc-100"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}

function OverviewPage({ runId }: { runId: string }) {
  const [data, setData] = useState<any>(null);
  usePoll(() => {
    if (!runId) return;
    getJson(`/api/overview?run_id=${encodeURIComponent(runId)}`).then(setData).catch(() => undefined);
  }, [runId]);
  if (!data) return <Empty />;
  return (
    <div className="space-y-4">
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Experiment" metric={data.experiment_name} />
        <MetricCard label="Iteration" metric={data.iteration} />
        <MetricCard label="Transitions" metric={data.total_transitions} />
        <MetricCard label="Duration" metric={data.training_duration_s} />
        <MetricCard label="ETA" metric={data.estimated_remaining} />
        <MetricCard label="Mean reward" metric={data.mean_reward} hint={`initial ${fmtMetric(data.mean_reward_initial)}`} />
        <MetricCard label="Standing fraction" metric={data.standing_success} hint="instantaneous physical test" />
        <MetricCard label="Episode standing success" metric={data.episode_standing_success} />
        <MetricCard label="Recovery success rate" metric={data.recovery_success} />
        <MetricCard label="Genuine recovery events" metric={data.recovery_events} />
        <MetricCard label="GPU utilization" metric={data.gpu_utilization} />
        <MetricCard label="Reward change" metric={data.reward_improvement_pct} />
        <MetricCard label="Throughput" metric={data.fps} />
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Metric health</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
          {Object.entries(data.health || {}).map(([key, value]: [string, any]) => (
            <div key={key} className="rounded-md border border-zinc-800 p-3">
              <div className="text-xs text-zinc-500">{key}</div>
              <div className={`text-sm font-medium ${statusTone(value.status)}`}>{value.status}</div>
            </div>
          ))}
        </CardContent>
      </Card>
      <InsightList insights={data.insights || []} />
    </div>
  );
}

function LivePage({ runId }: { runId: string }) {
  const [data, setData] = useState<any>(null);
  usePoll(() => {
    getJson(`/api/live?run_id=${encodeURIComponent(runId)}`).then(setData).catch(() => undefined);
  }, [runId]);
  if (!data) return <Empty />;
  if (!data.available) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Live snapshots unavailable</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2 text-sm text-zinc-400">
          <p>{data.reason}</p>
          <p>The native MuJoCo viewer remains the visual observer. DuckLab does not start a second simulation.</p>
          <ProcessList processes={data.processes || []} />
        </CardContent>
      </Card>
    );
  }
  const snap = data.snapshot || {};
  const ducks = snap.ducks || [];
  return (
    <div className="space-y-4">
      <div className="grid gap-3 md:grid-cols-4">
        <MetricCard label="Total ducks" metric={{ value: snap.total_ducks, status: "ok" }} />
        <MetricCard label="Visible ducks" metric={{ value: snap.visible_ducks, status: "ok" }} />
        <MetricCard label="Iteration" metric={{ value: snap.iteration, status: "ok" }} />
        <MetricCard label="Snapshot age" metric={{ value: data.age_s, status: data.stale ? "unavailable" : "ok", unit: "s" }} />
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Read-only training environments</CardTitle>
        </CardHeader>
        <CardContent className="overflow-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-zinc-500">
              <tr>
                {["ID", "Height", "Tilt", "Stand hold", "Fallen timer", "Recovery"].map((h) => (
                  <th key={h} className="pb-2 pr-4 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ducks.map((d: any) => (
                <tr key={d.id} className="border-t border-zinc-800">
                  <td className="py-2 pr-4">{d.id}</td>
                  <td className="py-2 pr-4">{d.height_m?.toFixed(3)} m</td>
                  <td className="py-2 pr-4">{d.tilt_deg?.toFixed(1)}°</td>
                  <td className="py-2 pr-4">{d.stand_hold_s?.toFixed(2)} s</td>
                  <td className="py-2 pr-4">{d.fallen_timer_s?.toFixed(2)} s</td>
                  <td className="py-2 pr-4">{d.recovery_state}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>
    </div>
  );
}

function LearningPage({ runId, runs }: { runId: string; runs: RunInfo[] }) {
  const [smooth, setSmooth] = useState(5);
  const [tag, setTag] = useState("Train/mean_reward");
  const [compareId, setCompareId] = useState("");
  const [data, setData] = useState<any>(null);
  const [other, setOther] = useState<any>(null);
  useEffect(() => {
    if (!runId) return;
    getJson(`/api/learning?run_id=${encodeURIComponent(runId)}&smooth=${smooth}`).then(setData);
  }, [runId, smooth]);
  useEffect(() => {
    if (!compareId) {
      setOther(null);
      return;
    }
    getJson(`/api/learning?run_id=${encodeURIComponent(compareId)}&smooth=${smooth}&tags=${encodeURIComponent(tag)}`).then(setOther);
  }, [compareId, tag, smooth]);
  const tags = data?.tags?.all || [];
  const series = useMemo(() => {
    const primary = data?.series?.[tag]?.points || [];
    const rows = [{ name: tag, points: primary, field: "smooth" as const }];
    if (other?.series?.[tag]?.points) rows.push({ name: `${tag} (compare)`, points: other.series[tag].points, field: "smooth" });
    return rows;
  }, [data, other, tag]);
  if (!data) return <Empty />;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        <select className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-sm" value={tag} onChange={(e) => setTag(e.target.value)}>
          {tags.map((t: string) => (
            <option key={t}>{t}</option>
          ))}
        </select>
        <select className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-sm" value={smooth} onChange={(e) => setSmooth(Number(e.target.value))}>
          {[1, 5, 10, 20].map((n) => (
            <option key={n} value={n}>
              MA {n}
            </option>
          ))}
        </select>
        <select className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-sm" value={compareId} onChange={(e) => setCompareId(e.target.value)}>
          <option value="">Compare run…</option>
          {runs.filter((r) => r.id !== runId).map((r) => (
            <option key={r.id} value={r.id}>
              {r.name}
            </option>
          ))}
        </select>
      </div>
      <Card>
        <CardContent className="pt-4">
          {data.series?.[tag]?.status === "unavailable" ? (
            <div className="text-sm text-zinc-500">unavailable: {data.series[tag].reason}</div>
          ) : (
            <MetricChart title={tag} series={series} />
          )}
        </CardContent>
      </Card>
      <div className="grid gap-3 md:grid-cols-2">
        <TagGroup title="Reward components" tags={data.tags?.reward_components || []} onPick={setTag} />
        <TagGroup title="PPO / train" tags={data.tags?.ppo || []} onPick={setTag} />
        <TagGroup title="Curriculum" tags={data.tags?.curriculum || []} onPick={setTag} />
        <TagGroup title="Performance" tags={data.tags?.performance || []} onPick={setTag} />
      </div>
    </div>
  );
}

function PhysicalPage({ runId }: { runId: string }) {
  const [data, setData] = useState<any>(null);
  useEffect(() => {
    if (runId) getJson(`/api/physical?run_id=${encodeURIComponent(runId)}`).then(setData);
  }, [runId]);
  if (!data) return <Empty />;
  const hist = data.history || [];
  return (
    <div className="space-y-4">
      <p className="text-sm text-zinc-400">{data.distinction}</p>
      <div className="grid gap-3 md:grid-cols-3">
        <MetricCard label="Instantaneous standing fraction" metric={data.instantaneous_standing_fraction} />
        <MetricCard label="Episode standing success" metric={data.episode_standing_success_rate} />
        <MetricCard label="Height" metric={data.height_m} />
        <MetricCard label="Body tilt" metric={data.tilt_deg} />
        <MetricCard label="Foot contact" metric={data.foot_contact} />
        <MetricCard label="Linear velocity" metric={data.linear_velocity} />
        <MetricCard label="Angular velocity" metric={data.angular_velocity} />
        <MetricCard label="Joint speed" metric={data.joint_speed} />
        <MetricCard label="Stable standing duration" metric={data.stable_standing_duration_s} />
      </div>
      {data.history_status === "unavailable" ? (
        <Unavailable reason={data.history_reason} />
      ) : (
        <Card>
          <CardContent className="pt-4">
            <MetricChart
              title="Standing fraction vs hold"
              series={[
                { name: "standing_frac", points: hist.map((p: any) => ({ step: p.iteration ?? 0, value: p.standing_frac ?? 0 })) },
                { name: "held_stand_frac", points: hist.map((p: any) => ({ step: p.iteration ?? 0, value: p.held_stand_frac ?? 0 })) },
              ]}
            />
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function RecoveryPage({ runId }: { runId: string }) {
  const [data, setData] = useState<any>(null);
  useEffect(() => {
    if (runId) getJson(`/api/recovery?run_id=${encodeURIComponent(runId)}`).then(setData);
  }, [runId]);
  if (!data) return <Empty />;
  return (
    <div className="space-y-4">
      <ul className="list-disc space-y-1 pl-5 text-sm text-zinc-400">
        {(data.rules || []).map((r: string) => (
          <li key={r}>{r}</li>
        ))}
      </ul>
      <div className="grid gap-3 md:grid-cols-3">
        <MetricCard label="Genuine recoveries" metric={data.genuine_recoveries} />
        <MetricCard label="Attempts" metric={data.recovery_attempts} />
        <MetricCard label="Success rate" metric={data.recovery_success_rate} />
        <MetricCard label="Latency from fall" metric={data.recovery_latency_s} />
        <MetricCard label="Fallen duration" metric={data.fallen_duration_s} />
        <MetricCard label="Falls / sim minute" metric={data.falls_per_sim_minute} />
        <MetricCard label="Failed recoveries" metric={data.failed_recoveries} />
        <MetricCard label="Resets" metric={data.reset_events} />
        <MetricCard label="Reset-to-stand (not recovery)" metric={data.reset_to_stand_events} />
      </div>
    </div>
  );
}

function LazinessPage({ runId }: { runId: string }) {
  const [data, setData] = useState<any>(null);
  useEffect(() => {
    if (runId) getJson(`/api/laziness?run_id=${encodeURIComponent(runId)}`).then(setData);
  }, [runId]);
  if (!data) return <Empty />;
  const hist = data.history || [];
  return (
    <div className="space-y-4">
      <div className="flex gap-2">
        <Badge>observational</Badge>
        <Badge>hypotheses only</Badge>
      </div>
      <ul className="list-disc space-y-1 pl-5 text-sm text-zinc-400">
        {(data.notes || []).map((n: string) => (
          <li key={n}>{n}</li>
        ))}
      </ul>
      <div className="grid gap-3 md:grid-cols-3">
        <MetricCard label="ALI" metric={data.ali} />
        <MetricCard label="ALI | unsuccessful" metric={data.ali_given_unsuccessful} />
        <MetricCard label="Unsuccessful inactivity" metric={data.unsuccessful_inactivity_duration_s} />
        <MetricCard label="Standing fraction" metric={data.standing_frac} />
        <MetricCard label="Mean reward" metric={data.reward_last} />
      </div>
      {hist.length > 0 && (
        <Card>
          <CardContent className="pt-4">
            <MetricChart
              title="ALI vs standing"
              series={[
                { name: "ALI", points: hist.map((p: any) => ({ step: p.iteration ?? 0, value: p.ali ?? 0 })) },
                { name: "standing_frac", points: hist.map((p: any) => ({ step: p.iteration ?? 0, value: p.standing_frac ?? 0 })) },
              ]}
            />
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function HardwarePage({ runId }: { runId: string }) {
  const [data, setData] = useState<any>(null);
  const [overview, setOverview] = useState<any>(null);
  usePoll(() => {
    getJson("/api/hardware").then(setData).catch(() => undefined);
    if (runId) getJson(`/api/overview?run_id=${encodeURIComponent(runId)}`).then(setOverview).catch(() => undefined);
  }, [runId]);
  if (!data) return <Empty />;
  const gpu = data.gpu || {};
  return (
    <div className="space-y-4">
      <div className="grid gap-3 md:grid-cols-3">
        <MetricCard label="GPU" metric={gpu.name} />
        <MetricCard label="GPU utilization" metric={gpu.utilization} />
        <MetricCard label="VRAM used" metric={gpu.memory_used_mb} />
        <MetricCard label="VRAM total" metric={gpu.memory_total_mb} />
        <MetricCard label="Temperature" metric={gpu.temperature_c} />
        <MetricCard label="Power" metric={gpu.power_w} />
        <MetricCard label="SM clock" metric={gpu.clock_sm_mhz} />
        <MetricCard label="Memory clock" metric={gpu.clock_mem_mhz} />
        <MetricCard label="CPU" metric={data.cpu_percent} />
        <MetricCard label="RAM" metric={data.ram_percent} />
        <MetricCard label="Swap" metric={data.swap_percent} />
        <MetricCard label="Training transitions / s" metric={overview?.fps} />
        <MetricCard label="Collection / simulation time" metric={overview?.collection_time_s} />
        <MetricCard label="PPO update time" metric={overview?.ppo_update_time_s} />
        <MetricCard label="Rendering FPS" metric={overview?.rendering_fps} />
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Bottleneck checks</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2 text-sm text-zinc-400">
          {(data.alerts || []).length === 0 && <div>No hardware alerts in the current sample.</div>}
          {(data.alerts || []).map((a: any, i: number) => (
            <div key={i} className="rounded-md border border-zinc-800 p-3">
              <div className="text-zinc-200">{a.kind}</div>
              <div>{a.detail}</div>
              {a.hypothesis && <div className="text-amber-300">Hypothesis, not a proven diagnosis.</div>}
            </div>
          ))}
        </CardContent>
      </Card>
    </div>
  );
}

function ExperimentsPage({ runs }: { runs: RunInfo[] }) {
  const [selected, setSelected] = useState<string[]>([]);
  const [data, setData] = useState<any>(null);
  const toggle = (id: string) => {
    setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id].slice(-6)));
  };
  useEffect(() => {
    if (selected.length === 0) {
      setData(null);
      return;
    }
    getJson(`/api/compare?ids=${encodeURIComponent(selected.join(","))}`).then(setData);
  }, [selected]);
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Discovered runs</CardTitle>
        </CardHeader>
        <CardContent className="max-h-80 overflow-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-zinc-500">
              <tr>
                <th></th>
                <th>Run</th>
                <th>Family</th>
                <th>Exp</th>
                <th>Iter</th>
                <th>Reward</th>
                <th>Checkpoints</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => (
                <tr key={run.id} className="border-t border-zinc-800">
                  <td className="py-2">
                    <input type="checkbox" checked={selected.includes(run.id)} onChange={() => toggle(run.id)} />
                  </td>
                  <td className="py-2 pr-3">{run.name}</td>
                  <td>{run.family}</td>
                  <td>{run.experiment || "—"}</td>
                  <td>{run.tensorboard.last_step ?? "unavailable"}</td>
                  <td>{run.tensorboard.mean_reward_last?.toFixed(3) ?? "unavailable"}</td>
                  <td>{run.checkpoints.length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardContent>
      </Card>
      {selected[0] && (
        <div className="flex gap-2">
          <a className="text-sm text-teal-300" href={`/api/export?run_id=${encodeURIComponent(selected[0])}&fmt=csv`}>
            Export CSV
          </a>
          <a className="text-sm text-teal-300" href={`/api/export?run_id=${encodeURIComponent(selected[0])}&fmt=json`}>
            Export JSON
          </a>
        </div>
      )}
      {data && (
        <Card>
          <CardHeader>
            <CardTitle>Comparison</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            {(data.runs || []).map((r: any) => (
              <div key={r.id} className="rounded-md border border-zinc-800 p-3">
                <div className="font-medium">{r.name}</div>
                <div className="text-zinc-400">
                  iter {r.iteration ?? "unavailable"} · transitions {r.transitions ?? "unavailable"} · duration{" "}
                  {r.duration_s ?? "unavailable"} · standing {r.standing_frac ?? "unavailable"} · recoveries{" "}
                  {r.recovery_events ?? "unavailable"}
                </div>
              </div>
            ))}
            {(data.differences || []).map((d: any) => (
              <div key={d.field} className="text-zinc-400">
                {d.field}: {JSON.stringify(d.values)}
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function InsightList({ insights }: { insights: any[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Automatic research insights</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        {insights.map((item) => (
          <div key={item.id} className="rounded-md border border-zinc-800 p-3">
            <div className="flex items-center gap-2">
              <div className="font-medium">{item.title}</div>
              {item.hypothesis && <Badge>hypothesis</Badge>}
            </div>
            <p className="mt-1 text-sm text-zinc-400">{item.claim}</p>
            <pre className="mt-2 overflow-auto text-[11px] text-zinc-500">{JSON.stringify(item.evidence, null, 2)}</pre>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}

function TagGroup({ title, tags, onPick }: { title: string; tags: string[]; onPick: (t: string) => void }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-wrap gap-2">
        {tags.length === 0 && <span className="text-sm text-zinc-500">unavailable</span>}
        {tags.map((t) => (
          <button key={t} className="rounded-full border border-zinc-700 px-2 py-1 text-xs text-zinc-300" onClick={() => onPick(t)}>
            {t}
          </button>
        ))}
      </CardContent>
    </Card>
  );
}

function ProcessList({ processes }: { processes: any[] }) {
  if (!processes.length) return <div>No training process detected.</div>;
  return (
    <ul className="space-y-1">
      {processes.map((p) => (
        <li key={p.pid}>
          pid {p.pid} {p.live_viewer ? "live viewer" : "headless"}
        </li>
      ))}
    </ul>
  );
}

function Unavailable({ reason }: { reason?: string }) {
  return <div className="rounded-md border border-zinc-800 p-4 text-sm text-zinc-500">unavailable{reason ? `: ${reason}` : ""}</div>;
}

function Empty() {
  return <div className="text-sm text-zinc-500">Loading real run data…</div>;
}

function usePoll(fn: () => void, deps: unknown[]) {
  useEffect(() => {
    fn();
    const id = window.setInterval(fn, 2000);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}
