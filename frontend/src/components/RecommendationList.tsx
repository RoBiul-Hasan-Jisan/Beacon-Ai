import type { Recommendation } from "@/lib/types";
import { Badge } from "./Badge";

const PRIORITY_VARIANT: Record<Recommendation["priority"], "danger" | "warning" | "success"> = {
  High: "danger",
  Medium: "warning",
  Low: "success",
};

export function RecommendationList({ recommendations }: { recommendations: Recommendation[] }) {
  return (
    <div>
      {recommendations.map((r, i) => (
        <div key={i} className="py-3.5 border-b border-line last:border-b-0">
          <div className="flex items-center gap-2 mb-1">
            <Badge variant={PRIORITY_VARIANT[r.priority]}>{r.priority}</Badge>
            <span className="font-semibold text-sm">{r.title}</span>
          </div>
          <div className="text-[13px] text-text-muted leading-relaxed">{r.detail}</div>
        </div>
      ))}
    </div>
  );
}
