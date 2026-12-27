import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export type Metric = {
  value: number | string | null;
  status: string;
  reason?: string | null;
  unit?: string | null;
  source?: string | null;
};

export function fmtMetric(m?: Metric | null, digits = 3): string {
  if (!m || m.status === "unavailable" || m.value === null || m.value === undefined) {
    return "unavailable";
  }
  if (typeof m.value === "number") {
    const n = Number.isInteger(m.value) ? String(m.value) : m.value.toFixed(digits);
    return m.unit ? `${n} ${m.unit}` : n;
  }
  return String(m.value);
}

export function statusTone(status?: string): string {
  if (status === "improving") return "text-emerald-400";
  if (status === "deteriorating") return "text-rose-400";
  if (status === "stable") return "text-sky-300";
  if (status === "unavailable" || status === "insufficient_data") return "text-zinc-500";
  return "text-zinc-300";
}
