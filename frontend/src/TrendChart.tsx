import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { formatClock, formatNumber } from "./format";
import type { LivePoint } from "./metrics";

export default function TrendChart({ points, metric, label, unit }: {
  points: LivePoint[];
  metric: "queueDepth" | "tokensPerSecond";
  label: string;
  unit: string;
}) {
  const times = points.filter(point => point.queueDepth !== null).map(point => point.time);
  const tickCount = Math.min(4, times.length);
  const ticks = Array.from({ length: tickCount }, (_, index) =>
    times[Math.round(index * (times.length - 1) / (tickCount - 1))]
  );
  return (
    <ResponsiveContainer width="100%" height={122} minWidth={0}>
      <AreaChart data={points} margin={{ top: 4, right: 10, bottom: 0, left: 0 }}>
        <CartesianGrid vertical={false} stroke="#e3ebef" />
        <XAxis dataKey="time" type="number" domain={["dataMin", "dataMax"]} ticks={ticks}
          tickFormatter={formatClock} axisLine={false} tickLine={false} tickMargin={8} tick={{ fontSize: 11, fill: "#50616e" }} />
        <YAxis width={40} domain={[0, "auto"]} allowDecimals={metric === "tokensPerSecond"} tickCount={4}
          axisLine={false} tickLine={false} tickMargin={8} tick={{ fontSize: 11, fill: "#50616e" }} />
        <Tooltip labelFormatter={time => formatClock(Number(time))}
          formatter={value => typeof value === "number" ? `${formatNumber(value)} ${unit}` : "Unavailable"} />
        <Area type="linear" dataKey={metric} name={label} stroke="#086c65" fill="#d5efea"
          strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}
