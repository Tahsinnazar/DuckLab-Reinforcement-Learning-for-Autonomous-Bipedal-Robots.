import { Card, CardContent, CardHeader, CardTitle } from "./ui/card";
import { fmtMetric, type Metric } from "../lib/utils";

export function MetricCard({
  label,
  metric,
  hint,
}: {
  label: string;
  metric?: Metric | null;
  hint?: string;
}) {
  const unavailable = !metric || metric.status === "unavailable" || metric.value === null;
  return (
    <Card>
      <CardHeader>
        <CardTitle>{label}</CardTitle>
      </CardHeader>
      <CardContent>
        <div className={`text-2xl font-semibold ${unavailable ? "text-zinc-500" : "text-zinc-50"}`}>
          {fmtMetric(metric)}
        </div>
        <div className="mt-1 text-xs text-zinc-500">{unavailable ? metric?.reason || hint || "unavailable" : hint}</div>
      </CardContent>
    </Card>
  );
}
