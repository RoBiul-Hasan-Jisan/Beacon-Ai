const COLOR_MAP: Record<string, string> = {
  Dropout: "#C0392B",
  Enrolled: "#B9770E",
  Graduate: "#1E8449",
};

export function ProbabilityBars({
  probabilities,
}: {
  probabilities: Record<string, number>;
}) {
  return (
    <div className="mt-3.5">
      {Object.entries(probabilities).map(([cls, p]) => (
        <div key={cls} className="flex items-center gap-3 mb-2.5">
          <div className="w-[90px] text-[12.5px] font-medium">{cls}</div>
          <div className="flex-1 h-5 bg-line rounded overflow-hidden">
            <div
              className="h-full flex items-center justify-end pr-2 text-[10.5px] text-white font-semibold transition-all duration-700"
              style={{ width: `${p}%`, background: COLOR_MAP[cls] || "#0F8B8D" }}
            >
              {p}%
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
