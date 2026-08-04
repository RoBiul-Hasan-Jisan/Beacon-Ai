"use client";

import type { FormField } from "@/lib/types";

export function PredictionForm({
  fields,
  groups,
  values,
  onChange,
}: {
  fields: FormField[];
  groups: string[];
  values: Record<string, number>;
  onChange: (name: string, value: number) => void;
}) {
  return (
    <div className="flex flex-col gap-6">
      {groups.map((group) => (
        <div key={group} className="bg-paper-card border border-line rounded-[10px] p-6">
          <div className="font-data text-xs tracking-wider uppercase text-brass mb-4 pb-2.5 border-b border-line">
            {group}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {fields
              .filter((f) => f.group === group)
              .map((f) => (
                <div key={f.name} className="flex flex-col gap-1.5">
                  <label className="text-[12.5px] font-medium" htmlFor={f.name}>
                    {f.label || f.name.trim()}
                  </label>
                  {f.type === "select" ? (
                    <select
                      id={f.name}
                      value={values[f.name] ?? f.default}
                      onChange={(e) => onChange(f.name, Number(e.target.value))}
                      className="font-body text-[13.5px] px-2.5 py-2 border border-line rounded-md bg-[#FCFBF8] focus:outline-none focus:border-brass focus:ring-2 focus:ring-brass/15"
                    >
                      {f.options?.map(([val, text]) => (
                        <option key={val} value={val}>
                          {text}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      id={f.name}
                      type="number"
                      step={f.step ?? 1}
                      min={f.min}
                      max={f.max}
                      value={values[f.name] ?? f.default}
                      onChange={(e) => onChange(f.name, Number(e.target.value))}
                      className="font-body text-[13.5px] px-2.5 py-2 border border-line rounded-md bg-[#FCFBF8] focus:outline-none focus:border-brass focus:ring-2 focus:ring-brass/15"
                    />
                  )}
                  {f.help && <span className="text-[11px] text-text-muted">{f.help}</span>}
                </div>
              ))}
          </div>
        </div>
      ))}
    </div>
  );
}
