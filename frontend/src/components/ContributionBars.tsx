import type { Contribution } from "@/lib/types";

export function ContributionBars({ contributions }: { contributions: Contribution[] }) {
  const maxAbs = Math.max(...contributions.map((c) => Math.abs(c.shap_value)), 0.01);

  return (
    <div>
      {contributions.map((c, i) => {
        const widthPct = (Math.abs(c.shap_value) / maxAbs) * 100;
        const isUp = c.direction === "increases";
        return (
          <div
            key={i}
            className="flex items-center gap-3 py-2.5 border-b border-line last:border-b-0"
          >
            <div className="w-[240px] shrink-0 text-[12.5px] capitalize">{c.description}</div>
            <div className="flex-1 h-2 bg-line rounded relative overflow-hidden">
              <div
                className={`h-full rounded ${isUp ? "bg-danger" : "bg-teal"}`}
                style={{ width: `${widthPct}%` }}
              />
            </div>
            <div className="w-[60px] text-right font-data text-xs text-text-muted">
              {c.shap_value.toFixed(3)}
            </div>
          </div>
        );
      })}
    </div>
  );
}
