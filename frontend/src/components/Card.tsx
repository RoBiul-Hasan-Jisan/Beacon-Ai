import { ReactNode } from "react";
import clsx from "clsx";

export function Card({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={clsx(
        "bg-paper-card border border-line rounded-[10px] p-6",
        className
      )}
    >
      {children}
    </div>
  );
}

export function SectionTitle({
  index,
  children,
}: {
  index?: string;
  children: ReactNode;
}) {
  return (
    <h2 className="font-display font-semibold text-[19px] text-ink-2 mb-4 flex items-center gap-2.5">
      {index && <span className="font-data text-xs text-brass">{index}</span>}
      {children}
    </h2>
  );
}
