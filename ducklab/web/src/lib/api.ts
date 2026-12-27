export async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) {
    throw new Error(`${path} failed: ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function postJson<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = (data as { detail?: unknown }).detail ?? data;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data as T;
}

export type RunInfo = {
  id: string;
  name: string;
  family: string;
  experiment: string | null;
  stale: boolean;
  tensorboard: {
    last_step: number | null;
    mean_reward_last: number | null;
    n_tags: number;
    tags: string[];
  };
  checkpoints: { name: string; path: string }[];
};
