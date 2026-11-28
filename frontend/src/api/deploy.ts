import { api } from "./client";

export type DeployTarget = "fastapi" | "streamlit";

export interface DeployCatalogTarget {
  key: string;
  label: string;
  description: string;
  ready: boolean;
}

export interface DeployableModel {
  id: string;
  algorithm: string;
  algorithm_label: string;
  task: string;
  target_column: string | null;
  dataset_name: string | null;
  n_features: number;
  primary_metric_name: string | null;
  primary_metric: number | null;
  created_at: string;
}

export interface BundleFile {
  path: string;
  size_bytes: number;
  /** null for binary or very large files (model.pkl). */
  content: string | null;
}

export interface BundleFeature {
  name: string;
  py_type: "float" | "str" | "bool";
  dtype: string;
  example: unknown;
  options: string[] | null;
}

export interface DeploymentSummary {
  id: string;
  project_id: string;
  target_type: DeployTarget;
  service_name: string;
  model_id: string | null;
  model_label: string | null;
  created_at: string;
  download_url: string;
}

export interface DeploymentDetail extends DeploymentSummary {
  slug: string;
  task: string | null;
  files: BundleFile[];
  features: BundleFeature[];
  sample_request: { instances: Record<string, unknown>[] };
  metadata: Record<string, unknown>;
}

export interface DeployPredictResponse {
  predictions: unknown[];
  probabilities: Record<string, number>[] | null;
}

/** Turn the API's "/api/v1/..." path into a URL the browser can open. */
export function deployDownloadUrl(path: string): string {
  const base = (api.defaults.baseURL ?? "").replace(/\/$/, "");
  return base + path.replace(/^\/api\/v1/, "");
}

export const deployApi = {
  catalog: () => api.get<{ targets: DeployCatalogTarget[] }>("/deploy/catalog").then((r) => r.data.targets),
  models: (projectId: string) =>
    api.get<DeployableModel[]>("/deploy/models", { params: { project_id: projectId } }).then((r) => r.data),
  list: (projectId: string) =>
    api.get<DeploymentSummary[]>("/deploy", { params: { project_id: projectId } }).then((r) => r.data),
  get: (id: string) => api.get<DeploymentDetail>(`/deploy/${id}`).then((r) => r.data),
  generate: (body: { project_id: string; model_id: string; target_type: DeployTarget; service_name?: string }) =>
    api.post<DeploymentDetail>("/deploy/generate", body).then((r) => r.data),
  predict: (id: string, instances: Record<string, unknown>[]) =>
    api.post<DeployPredictResponse>(`/deploy/${id}/predict`, { instances }).then((r) => r.data),
  remove: (id: string) => api.delete(`/deploy/${id}`).then((r) => r.data),
};
