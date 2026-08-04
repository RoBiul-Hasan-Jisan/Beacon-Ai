import { Card } from "./Card";

export function KpiCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub?: string;
}) {
  return (
    <Card className="relative overflow-hidden">
      <div className="absolute top-0 left-0 w-1 h-full bg-brass" />
      <div className="text-[11.5px] tracking-wide uppercase text-text-muted mb-2.5 font-semibold">
        {label}
      </div>
      <div className="font-display font-semibold text-[30px] text-ink-2 leading-none">
        {value}
      </div>
      {sub && <div className="text-[12.5px] text-text-muted mt-1.5">{sub}</div>}
    </Card>
  );
}
