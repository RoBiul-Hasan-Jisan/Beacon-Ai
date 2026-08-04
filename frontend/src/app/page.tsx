"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { api, ApiRequestError } from "@/lib/api";
import type { DashboardData } from "@/lib/types";
import { Card, SectionTitle } from "@/components/Card";
import { KpiCard } from "@/components/KpiCard";
import { Badge } from "@/components/Badge";
import { LoadingState, ErrorState } from "@/components/StatusStates";

const COLOR_MAP: Record<string, string> = {
  Dropout: "#C0392B",
  Enrolled: "#B9770E",
  Graduate: "#1E8449",
};

export default function DashboardPage() {
  const [data, setData] = useState<DashboardData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .dashboard()
      .then(setData)
      .catch((e: ApiRequestError) => setError(e.message));
  }, []);

  if (error) return <ErrorState message={error} />;
  if (!data) return <LoadingState label="Loading dashboard..." />;

  const { metadata, best_metrics, target_distribution, model_comparison } = data;
  const pieData = Object.entries(target_distribution).map(([name, value]) => ({ name, value }));

  return (
    <div>
      <div className="font-data text-[11px] tracking-widest uppercase text-brass mb-1.5">
        Record 001 — Overview
      </div>
      <h1 className="font-display font-semibold text-[32px] text-ink-2 mb-2">
        Institutional Dashboard
      </h1>
      <p className="text-text-muted text-[14.5px] mb-8 max-w-2xl leading-relaxed">
        A live summary of the Explainable AI Student Success Prediction System —
        trained on {metadata.dataset_shape[0]} student records across{" "}
        {metadata.n_features} features to forecast Dropout, Enrolled, or Graduate
        outcomes.
      </p>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4.5 mb-9">
        <KpiCard
          label="Best Model"
          value={metadata.best_model_name}
          sub="Selected by test macro-F1 across 6 candidates"
        />
        <KpiCard
          label="Test Accuracy"
          value={`${(best_metrics.accuracy * 100).toFixed(1)}%`}
          sub={`On ${metadata.test_set_size} held-out students`}
        />
        <KpiCard
          label="Macro F1-Score"
          value={`${(best_metrics.f1_macro * 100).toFixed(1)}%`}
          sub="Balanced across Dropout / Enrolled / Graduate"
        />
        <KpiCard
          label="ROC-AUC (OvR)"
          value={`${(best_metrics.roc_auc_ovr_macro * 100).toFixed(1)}%`}
          sub={`Matthews Corr. Coef: ${best_metrics.mcc.toFixed(3)}`}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[1.3fr_1fr] gap-6 mb-8">
        <Card>
          <SectionTitle index="01">Outcome Distribution</SectionTitle>
          <div className="h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={pieData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={90}>
                  {pieData.map((entry) => (
                    <Cell key={entry.name} fill={COLOR_MAP[entry.name] || "#0F8B8D"} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <SectionTitle index="02">Model Leaderboard</SectionTitle>
          <table className="w-full text-[13.5px] border-collapse">
            <thead>
              <tr>
                <th className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2">
                  Model
                </th>
                <th className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2">
                  Macro F1
                </th>
                <th className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2">
                  Accuracy
                </th>
                <th className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2">
                  MCC
                </th>
              </tr>
            </thead>
            <tbody>
              {metadata.all_models_ranked.map((name) => {
                const m = model_comparison[name];
                return (
                  <tr key={name} className="border-b border-line hover:bg-brass/5">
                    <td className="py-2.5">
                      {name}{" "}
                      {name === metadata.best_model_name && (
                        <Badge variant="success">Best</Badge>
                      )}
                    </td>
                    <td className="py-2.5 font-data">{(m.f1_macro * 100).toFixed(1)}%</td>
                    <td className="py-2.5 font-data">{(m.accuracy * 100).toFixed(1)}%</td>
                    <td className="py-2.5 font-data">{m.mcc.toFixed(3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Card>
      </div>

      <Card className="mb-8">
        <SectionTitle index="03">Get Started</SectionTitle>
        <p className="text-[13.5px] text-text-muted leading-relaxed mb-4 max-w-2xl">
          Run a prediction for an individual student to see their risk score, prediction
          confidence, SHAP-based explanation, and personalized intervention recommendations
          — or explore the full analytics dashboard for global model behavior.
        </p>
        <div className="flex gap-2.5">
          <Link
            href="/predict"
            className="inline-flex items-center gap-2 px-5 py-3 rounded-lg text-sm font-semibold bg-ink-2 text-white hover:bg-ink transition-colors"
          >
            New Student Prediction
          </Link>
          <Link
            href="/analytics"
            className="inline-flex items-center gap-2 px-5 py-3 rounded-lg text-sm font-semibold border-[1.5px] border-ink-2 text-ink-2 hover:bg-ink-2/5 transition-colors"
          >
            View Analytics
          </Link>
        </div>
      </Card>
    </div>
  );
}
