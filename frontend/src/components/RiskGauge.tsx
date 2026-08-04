"use client";

const COLOR_MAP: Record<string, string> = {
  danger: "#C0392B",
  warning: "#B9770E",
  success: "#1E8449",
};

export function RiskGauge({
  score,
  bandClass,
  bandLabel,
}: {
  score: number;
  bandClass: string;
  bandLabel: string;
}) {
  const radius = 70;
  const stroke = 14;
  const normalizedRadius = radius - stroke / 2;
  const circumference = normalizedRadius * 2 * Math.PI;
  const offset = circumference - (Math.min(Math.max(score, 0), 100) / 100) * circumference;
  const color = COLOR_MAP[bandClass] || "#1B2A4A";

  return (
    <div className="flex flex-col items-center">
      <div className="relative" style={{ width: radius * 2, height: radius * 2 }}>
        <svg height={radius * 2} width={radius * 2}>
          <circle
            stroke="#E4DFD3"
            fill="transparent"
            strokeWidth={stroke}
            r={normalizedRadius}
            cx={radius}
            cy={radius}
          />
          <circle
            stroke={color}
            fill="transparent"
            strokeWidth={stroke}
            strokeDasharray={`${circumference} ${circumference}`}
            style={{
              strokeDashoffset: offset,
              transition: "stroke-dashoffset 0.8s ease",
              transformOrigin: "50% 50%",
              transform: "rotate(-90deg)",
            }}
            strokeLinecap="round"
            r={normalizedRadius}
            cx={radius}
            cy={radius}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="font-display font-bold text-[36px]" style={{ color }}>
            {Math.round(score)}
          </span>
        </div>
      </div>
      <div className="text-xs uppercase tracking-wide text-text-muted mt-2 font-semibold">
        {bandLabel}
      </div>
    </div>
  );
}
