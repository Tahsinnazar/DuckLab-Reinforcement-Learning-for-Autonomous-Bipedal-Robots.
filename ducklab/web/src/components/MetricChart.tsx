import { useEffect, useRef } from "react";
import * as echarts from "echarts";

type Point = { step: number; value: number; smooth?: number };

export function MetricChart({
  title,
  series,
  xKey = "step",
}: {
  title: string;
  series: { name: string; points: Point[]; field?: "value" | "smooth" }[];
  xKey?: "step";
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current, undefined, { renderer: "canvas" });
    chart.setOption({
      backgroundColor: "transparent",
      title: { text: title, left: 0, textStyle: { color: "#cbd5e1", fontSize: 12, fontWeight: 500 } },
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, textStyle: { color: "#94a3b8" } },
      grid: { left: 42, right: 16, top: 36, bottom: 28 },
      xAxis: {
        type: "value",
        name: xKey,
        axisLabel: { color: "#64748b" },
        splitLine: { lineStyle: { color: "#1f2937" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#64748b" },
        splitLine: { lineStyle: { color: "#1f2937" } },
      },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 16, bottom: 4 }],
      series: series.map((s) => ({
        name: s.name,
        type: "line",
        showSymbol: false,
        data: s.points.map((p) => [p.step, s.field === "smooth" ? (p.smooth ?? p.value) : p.value]),
      })),
    });
    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.dispose();
    };
  }, [title, series, xKey]);
  return <div ref={ref} className="h-72 w-full" />;
}
