import { useCallback, useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import clsx from "clsx";
import { Download, Package, Play, Rocket, Trash2 } from "lucide-react";

import PageHeader from "@/components/PageHeader";
import Card from "@/components/Card";
import CodeBlock from "@/components/CodeBlock";
import EmptyState from "@/components/EmptyState";
import { useProjectStore } from "@/store/projectStore";
import {
  deployApi,
  deployDownloadUrl,
  type DeployCatalogTarget,
  type DeployableModel,
  type DeploymentDetail,
  type DeploymentSummary,
  type DeployPredictResponse,
  type DeployTarget,
} from "@/api";

const TARGET_LABEL: Record<string, string> = { fastapi: "FastAPI service", streamlit: "Streamlit demo" };

function formatMetric(m: DeployableModel) {
  if (m.primary_metric == null || !m.primary_metric_name) return null;
  return `${m.primary_metric_name} ${m.primary_metric.toFixed(3)}`;
}

function runCommands(d: DeploymentDetail) {
  const zip = `${d.slug}.zip`;
  const run = d.target_type === "streamlit"
    ? "streamlit run streamlit_app.py          # http://localhost:8501"
    : "uvicorn main:app --port 8000            # http://localhost:8000/docs";
  const port = d.target_type === "streamlit" ? "8501:8501" : "8000:8000";
  return [
    `# Unzip ${zip}, then either run it with Python…`,
    `cd ${d.slug}`,
    "python -m venv .venv && source .venv/bin/activate   # Windows: .\\.venv\\Scripts\\activate",
    "pip install -r requirements.txt",
    run,
    "",
    "# …or with Docker",
    `docker build -t ${d.slug} .`,
    `docker run --rm -p ${port} ${d.slug}`,
  ].join("\n");
}

function fileLanguage(path: string) {
  if (path.endsWith(".py")) return "python";
  if (path.endsWith(".json")) return "json";
  if (path.endsWith(".md")) return "markdown";
  if (path === "Dockerfile") return "dockerfile";
  return "text";
}

function formatBytes(n: number) {
  return n >= 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
}

export default function DeploymentStudio() {
  const projectId = useProjectStore((s) => s.currentId);
  const navigate = useNavigate();

  const [targets, setTargets] = useState<DeployCatalogTarget[]>([]);
  const [models, setModels] = useState<DeployableModel[] | null>(null);
  const [deployments, setDeployments] = useState<DeploymentSummary[]>([]);
  const [modelId, setModelId] = useState<string | null>(null);
  const [target, setTarget] = useState<DeployTarget>("fastapi");
  const [serviceName, setServiceName] = useState("");
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [detail, setDetail] = useState<DeploymentDetail | null>(null);
  const [activeFile, setActiveFile] = useState<string>("");
  const [tryText, setTryText] = useState("");
  const [tryResult, setTryResult] = useState<DeployPredictResponse | null>(null);
  const [tryError, setTryError] = useState<string | null>(null);
  const [trying, setTrying] = useState(false);

  useEffect(() => {
    deployApi.catalog().then(setTargets).catch(() => setTargets([]));
  }, []);

  const refresh = useCallback(async () => {
    if (!projectId) return;
    const [m, d] = await Promise.all([deployApi.models(projectId), deployApi.list(projectId)]);
    setModels(m);
    setDeployments(d);
    setModelId((cur) => (cur && m.some((x) => x.id === cur) ? cur : m[0]?.id ?? null));
  }, [projectId]);

  useEffect(() => {
    setModels(null);
    setDetail(null);
    refresh().catch((e) => setError((e as Error).message));
  }, [refresh]);

  const selectedModel = useMemo(() => models?.find((m) => m.id === modelId) ?? null, [models, modelId]);
  const defaultName = selectedModel
    ? `${selectedModel.target_column ?? selectedModel.task} ${selectedModel.algorithm_label}`
    : "";

  function openDetail(d: DeploymentDetail) {
    setDetail(d);
    setActiveFile(d.files.find((f) => f.path === "main.py" || f.path === "streamlit_app.py")?.path ?? d.files[0]?.path ?? "");
    setTryText(JSON.stringify(d.sample_request.instances, null, 2));
    setTryResult(null);
    setTryError(null);
  }

  async function generate() {
    if (!projectId || !modelId) return;
    setGenerating(true);
    setError(null);
    try {
      const d = await deployApi.generate({
        project_id: projectId, model_id: modelId, target_type: target,
        service_name: serviceName.trim() || undefined,
      });
      openDetail(d);
      setDeployments(await deployApi.list(projectId));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setGenerating(false);
    }
  }

  async function open(id: string) {
    try {
      openDetail(await deployApi.get(id));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function remove(id: string) {
    if (!projectId || !window.confirm("Delete this package? The .zip and its files are removed.")) return;
    try {
      await deployApi.remove(id);
      if (detail?.id === id) setDetail(null);
      setDeployments(await deployApi.list(projectId));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function tryIt() {
    if (!detail) return;
    setTryError(null);
    setTryResult(null);
    let instances: unknown;
    try {
      instances = JSON.parse(tryText);
    } catch {
      setTryError("That isn't valid JSON. Enter a list of rows, e.g. [{\"age\": 40}].");
      return;
    }
    const rows = Array.isArray(instances) ? instances : [instances];
    setTrying(true);
    try {
      setTryResult(await deployApi.predict(detail.id, rows as Record<string, unknown>[]));
    } catch (e) {
      setTryError((e as Error).message);
    } finally {
      setTrying(false);
    }
  }

  const file = detail?.files.find((f) => f.path === activeFile);

  return (
    <div className="mx-auto max-w-7xl px-8 py-8">
      <PageHeader
        title="Deployment Studio"
        accent="text-studio-deploy"
        subtitle="Package a trained model as something you can run anywhere: a FastAPI prediction API or a Streamlit demo, each with a Dockerfile, pinned requirements and a README."
      />

      {!projectId ? (
        <EmptyState icon={<Rocket size={28} />} title="Pick a project first" description="Choose or create a project in the sidebar." />
      ) : (
        <div className="grid gap-6 lg:grid-cols-[360px_minmax(0,1fr)]">
          {/* ─── Left: build a package ─── */}
          <div className="space-y-5">
            <Card title="1. Choose a model" subtitle="Models trained in ML Studio for this project.">
              {models === null ? (
                <p className="text-sm text-slate-500">Loading…</p>
              ) : models.length === 0 ? (
                <div className="space-y-3 text-sm text-slate-400">
                  <p>There are no trained models in this project yet.</p>
                  <button className="btn-ghost" onClick={() => navigate("/ml")}>Train one in ML Studio</button>
                </div>
              ) : (
                <ul className="space-y-2" role="radiogroup" aria-label="Model to package">
                  {models.map((m) => (
                    <li key={m.id}>
                      <button
                        role="radio"
                        aria-checked={m.id === modelId}
                        onClick={() => setModelId(m.id)}
                        className={clsx(
                          "w-full rounded-lg border px-3 py-2.5 text-left transition-colors",
                          m.id === modelId
                            ? "border-studio-deploy/70 bg-studio-deploy/10"
                            : "border-bg-border bg-bg-panel hover:border-slate-600"
                        )}
                      >
                        <div className="flex items-baseline justify-between gap-2">
                          <span className="font-medium text-slate-100">{m.algorithm_label}</span>
                          {formatMetric(m) && <span className="shrink-0 text-xs text-slate-400">{formatMetric(m)}</span>}
                        </div>
                        <div className="mt-0.5 text-xs text-slate-500">
                          {m.task}{m.target_column ? ` of ${m.target_column}` : ""} · {m.n_features} features
                          {m.dataset_name ? ` · ${m.dataset_name}` : ""}
                        </div>
                        <div className="mt-0.5 text-xs text-slate-600">{new Date(m.created_at).toLocaleString()}</div>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </Card>

            <Card title="2. Choose what to generate">
              <div className="space-y-2" role="radiogroup" aria-label="Package type">
                {targets.map((t) => (
                  <button
                    key={t.key}
                    role="radio"
                    aria-checked={target === t.key}
                    disabled={!t.ready}
                    onClick={() => t.ready && setTarget(t.key as DeployTarget)}
                    className={clsx(
                      "w-full rounded-lg border px-3 py-2.5 text-left transition-colors disabled:cursor-not-allowed",
                      !t.ready && "opacity-50",
                      target === t.key
                        ? "border-studio-deploy/70 bg-studio-deploy/10"
                        : "border-bg-border bg-bg-panel enabled:hover:border-slate-600"
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-slate-100">{t.label}</span>
                      {!t.ready && <span className="text-[11px] text-slate-500">Planned</span>}
                    </div>
                    <div className="mt-0.5 text-xs text-slate-500">{t.description}</div>
                  </button>
                ))}
              </div>
            </Card>

            <Card title="3. Name it and generate">
              <label className="label" htmlFor="service-name">Service name</label>
              <input
                id="service-name"
                className="input"
                placeholder={defaultName || "e.g. Churn predictor"}
                value={serviceName}
                onChange={(e) => setServiceName(e.target.value)}
              />
              <button
                className="btn-primary mt-4 w-full bg-studio-deploy"
                disabled={!modelId || generating}
                onClick={generate}
              >
                <Package size={16} /> {generating ? "Generating…" : `Generate ${TARGET_LABEL[target] ?? "package"}`}
              </button>
              {error && <p className="mt-3 text-sm text-red-400" role="alert">{error}</p>}
            </Card>

            {deployments.length > 0 && (
              <Card title="Generated packages" subtitle={`${deployments.length} in this project`}>
                <ul className="space-y-1.5">
                  {deployments.map((d) => (
                    <li key={d.id} className="flex items-center gap-2">
                      <button
                        onClick={() => open(d.id)}
                        className={clsx(
                          "min-w-0 flex-1 rounded-lg border px-3 py-2 text-left transition-colors",
                          detail?.id === d.id ? "border-studio-deploy/70 bg-studio-deploy/10" : "border-bg-border bg-bg-panel hover:border-slate-600"
                        )}
                      >
                        <div className="truncate text-sm font-medium text-slate-100">{d.service_name}</div>
                        <div className="truncate text-xs text-slate-500">
                          {TARGET_LABEL[d.target_type] ?? d.target_type} · {d.model_label} · {new Date(d.created_at).toLocaleString()}
                        </div>
                      </button>
                      <button
                        className="rounded-md p-2 text-slate-500 hover:bg-bg-panel hover:text-red-400"
                        title="Delete package"
                        aria-label={`Delete ${d.service_name}`}
                        onClick={() => remove(d.id)}
                      >
                        <Trash2 size={15} />
                      </button>
                    </li>
                  ))}
                </ul>
              </Card>
            )}
          </div>

          {/* ─── Right: the generated package ─── */}
          <div className="min-w-0 space-y-5">
            {!detail ? (
              <EmptyState
                icon={<Package size={28} />}
                title="No package open"
                description="Generate a package, or open one from the list, to see its files, download it and try the model."
              />
            ) : (
              <>
                <Card
                  title={detail.service_name}
                  subtitle={`${TARGET_LABEL[detail.target_type] ?? detail.target_type} for ${detail.model_label} · ${detail.files.length} files`}
                  action={
                    <a className="btn-primary bg-studio-deploy" href={deployDownloadUrl(detail.download_url)} download>
                      <Download size={16} /> Download .zip
                    </a>
                  }
                >
                  <p className="mb-3 text-sm text-slate-400">
                    Runs without AI Engineering Studio. The requirements are pinned to the library versions the model was trained with.
                  </p>
                  <CodeBlock code={runCommands(detail)} language="bash" />
                </Card>

                <Card title="Try it" subtitle="Score rows with the packaged model. Missing fields are filled in by the model's preprocessing.">
                  <label className="label" htmlFor="try-json">Rows (JSON)</label>
                  <textarea
                    id="try-json"
                    className="input min-h-[160px] font-mono text-xs leading-relaxed"
                    spellCheck={false}
                    value={tryText}
                    onChange={(e) => setTryText(e.target.value)}
                  />
                  <div className="mt-3 flex items-center gap-3">
                    <button className="btn-primary bg-studio-deploy" onClick={tryIt} disabled={trying}>
                      <Play size={15} /> {trying ? "Predicting…" : "Run prediction"}
                    </button>
                    <button className="btn-ghost" onClick={() => setTryText(JSON.stringify(detail.sample_request.instances, null, 2))}>
                      Reset to sample
                    </button>
                  </div>
                  {tryError && <p className="mt-3 text-sm text-red-400" role="alert">{tryError}</p>}
                  {tryResult && (
                    <ol className="mt-4 space-y-3">
                      {tryResult.predictions.map((p, i) => (
                        <li key={i} className="rounded-lg border border-bg-border bg-bg-panel p-3">
                          <div className="text-sm text-slate-300">
                            Row {i + 1}: <span className="font-semibold text-studio-deploy">{String(p)}</span>
                          </div>
                          {tryResult.probabilities?.[i] && (
                            <div className="mt-2 space-y-1">
                              {Object.entries(tryResult.probabilities[i]).map(([label, prob]) => (
                                <div key={label} className="flex items-center gap-2 text-xs text-slate-400">
                                  <span className="w-16 shrink-0 truncate">{label}</span>
                                  <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-bg-card">
                                    <span className="block h-full rounded-full bg-studio-deploy" style={{ width: `${(prob * 100).toFixed(1)}%` }} />
                                  </span>
                                  <span className="w-12 text-right tabular-nums">{(prob * 100).toFixed(1)}%</span>
                                </div>
                              ))}
                            </div>
                          )}
                        </li>
                      ))}
                    </ol>
                  )}
                </Card>

                <Card title="Files">
                  <div className="mb-3 flex flex-wrap gap-1.5" role="tablist" aria-label="Package files">
                    {detail.files.map((f) => (
                      <button
                        key={f.path}
                        role="tab"
                        aria-selected={f.path === activeFile}
                        onClick={() => setActiveFile(f.path)}
                        className={clsx(
                          "rounded-md border px-2.5 py-1 font-mono text-xs transition-colors",
                          f.path === activeFile
                            ? "border-studio-deploy/70 bg-studio-deploy/10 text-slate-100"
                            : "border-bg-border text-slate-400 hover:text-slate-200"
                        )}
                      >
                        {f.path}
                      </button>
                    ))}
                  </div>
                  {file && (file.content != null ? (
                    <CodeBlock code={file.content} language={fileLanguage(file.path)} filename={file.path} />
                  ) : (
                    <p className="rounded-lg border border-bg-border bg-bg-panel p-4 text-sm text-slate-400">
                      {file.path} ({formatBytes(file.size_bytes)}) is binary. It's included in the .zip.
                    </p>
                  ))}
                </Card>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
