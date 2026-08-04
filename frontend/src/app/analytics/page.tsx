"use client";

import { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { api, ApiRequestError } from "@/lib/api";
import type { AnalyticsData } from "@/lib/types";
import { Card, SectionTitle } from "@/components/Card";
import { Badge } from "@/components/Badge";
import { LoadingState, ErrorState } from "@/components/StatusStates";

export default function AnalyticsPage() {
  const [data, setData] = useState<AnalyticsData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .analytics()
      .then(setData)
      .catch((e: ApiRequestError) => setError(e.message));
  }, []);

  if (error) return <ErrorState message={error} />;
  if (!data) return <LoadingState label="Loading analytics..." />;

  const { metadata, model_comparison, global_importance, eda_summary } = data;

  const modelChartData = metadata.all_models_ranked.map((name) => ({
    name,
    "Macro F1 (%)": +(model_comparison[name].f1_macro * 100).toFixed(1),
    "Accuracy (%)": +(model_comparison[name].accuracy * 100).toFixed(1),
  }));

  const importanceChartData = [...global_importance].reverse();

  return (
    <div>
      <div className="font-data text-[11px] tracking-widest uppercase text-brass mb-1.5">
        Record 003 — Model Analytics
      </div>
      <h1 className="font-display font-semibold text-[32px] text-ink-2 mb-2">
        Analytics Dashboard
      </h1>
      <p className="text-text-muted text-[14.5px] mb-8 max-w-2xl leading-relaxed">
        Global model comparison, cross-validation stability, and SHAP-based global
        feature importance across the six candidate algorithms trained on this dataset.
      </p>

      <Card className="mb-8 overflow-x-auto">
        <SectionTitle index="01">Model Comparison</SectionTitle>
        <table className="w-full text-[13.5px] border-collapse min-w-[720px]">
          <thead>
            <tr>
              {["Model", "Accuracy", "Precision (M)", "Recall (M)", "F1 (M)", "ROC-AUC", "MCC", "CV F1 (mean ± std)"].map(
                (h) => (
                  <th
                    key={h}
                    className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2"
                  >
                    {h}
                  </th>
                )
              )}
            </tr>
          </thead>
          <tbody>
            {metadata.all_models_ranked.map((name) => {
              const m = model_comparison[name];
              return (
                <tr key={name} className="border-b border-line hover:bg-brass/5">
                  <td className="py-2.5">
                    {name}{" "}
                    {name === metadata.best_model_name && <Badge variant="success">Best</Badge>}
                  </td>
                  <td className="py-2.5 font-data">{(m.accuracy * 100).toFixed(1)}%</td>
                  <td className="py-2.5 font-data">{(m.precision_macro * 100).toFixed(1)}%</td>
                  <td className="py-2.5 font-data">{(m.recall_macro * 100).toFixed(1)}%</td>
                  <td className="py-2.5 font-data">{(m.f1_macro * 100).toFixed(1)}%</td>
                  <td className="py-2.5 font-data">{(m.roc_auc_ovr_macro * 100).toFixed(1)}%</td>
                  <td className="py-2.5 font-data">{m.mcc.toFixed(3)}</td>
                  <td className="py-2.5 font-data">
                    {(m.cv_f1_macro_mean * 100).toFixed(1)}% ± {(m.cv_f1_macro_std * 100).toFixed(2)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
        <Card>
          <SectionTitle index="02">Model Comparison Chart</SectionTitle>
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E4DFD3" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-20} textAnchor="end" height={60} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="Macro F1 (%)" fill="#0F8B8D" />
                <Bar dataKey="Accuracy (%)" fill="#B08D57" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <SectionTitle index="03">Global Feature Importance (SHAP)</SectionTitle>
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={importanceChartData} layout="vertical" margin={{ left: 40 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E4DFD3" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={150}
                  tick={{ fontSize: 10 }}
                />
                <Tooltip />
                <Bar dataKey="importance" fill="#1B2A4A" name="Mean |SHAP value|" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <SectionTitle index="04">Dataset Snapshot</SectionTitle>
          <table className="w-full text-[13.5px]">
            <tbody>
              <tr className="border-b border-line">
                <td className="py-2.5">Total Samples</td>
                <td className="py-2.5 font-data text-right">{eda_summary.n_samples}</td>
              </tr>
              <tr className="border-b border-line">
                <td className="py-2.5">Total Features</td>
                <td className="py-2.5 font-data text-right">{eda_summary.n_features}</td>
              </tr>
              <tr className="border-b border-line">
                <td className="py-2.5">Missing Values</td>
                <td className="py-2.5 font-data text-right">{eda_summary.missing_values_total}</td>
              </tr>
              <tr className="border-b border-line">
                <td className="py-2.5">Test Set Size</td>
                <td className="py-2.5 font-data text-right">{metadata.test_set_size}</td>
              </tr>
              <tr>
                <td className="py-2.5">Trained At</td>
                <td className="py-2.5 font-data text-right">{metadata.trained_at}</td>
              </tr>
            </tbody>
          </table>
        </Card>

        <Card>
          <SectionTitle index="05">Class Distribution (raw)</SectionTitle>
          <table className="w-full text-[13.5px]">
            <thead>
              <tr>
                <th className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2">
                  Class
                </th>
                <th className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2">
                  Count
                </th>
                <th className="text-left text-[11px] uppercase tracking-wide text-text-muted pb-2 border-b-2 border-ink-2">
                  Share
                </th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(eda_summary.target_distribution).map(([cls, count]) => (
                <tr key={cls} className="border-b border-line last:border-b-0">
                  <td className="py-2.5">
                    <Badge variant={cls as "Dropout" | "Enrolled" | "Graduate"}>{cls}</Badge>
                  </td>
                  <td className="py-2.5 font-data">{count}</td>
                  <td className="py-2.5 font-data">
                    {((count / eda_summary.n_samples) * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
    </div>
  );
}
