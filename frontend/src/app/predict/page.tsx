"use client";

import { useEffect, useState } from "react";
import { api, ApiRequestError } from "@/lib/api";
import type { FormSchema, PredictionResult } from "@/lib/types";
import { PredictionForm } from "@/components/PredictionForm";
import { ResultPanel } from "@/components/ResultPanel";
import { LoadingState, ErrorState } from "@/components/StatusStates";

export default function PredictPage() {
  const [schema, setSchema] = useState<FormSchema | null>(null);
  const [values, setValues] = useState<Record<string, number>>({});
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .formSchema()
      .then((data) => {
        setSchema(data);
        const defaults: Record<string, number> = {};
        data.fields.forEach((f) => {
          defaults[f.name] = f.default;
        });
        setValues(defaults);
      })
      .catch((e: ApiRequestError) => setError(e.message));
  }, []);

  const handleChange = (name: string, value: number) => {
    setValues((prev) => ({ ...prev, [name]: value }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const prediction = await api.predict(values);
      setResult(prediction);
    } catch (err) {
      setError(err instanceof ApiRequestError ? err.message : "Prediction failed.");
    } finally {
      setSubmitting(false);
    }
  };

  if (error && !schema) return <ErrorState message={error} />;
  if (!schema) return <LoadingState label="Loading prediction form..." />;

  return (
    <div>
      <div className="font-data text-[11px] tracking-widest uppercase text-brass mb-1.5">
        Record 002 — Individual Assessment
      </div>
      <h1 className="font-display font-semibold text-[32px] text-ink-2 mb-2">
        Student Prediction
      </h1>
      <p className="text-text-muted text-[14.5px] mb-8 max-w-2xl leading-relaxed">
        Enter a student&apos;s academic, financial, and demographic profile to
        generate a risk-of-dropout score, prediction confidence, and a SHAP-based
        explanation of the model&apos;s reasoning.
      </p>

      <form onSubmit={handleSubmit}>
        <PredictionForm
          fields={schema.fields}
          groups={schema.groups}
          values={values}
          onChange={handleChange}
        />

        <div className="mt-6">
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 px-5.5 py-3 rounded-lg text-sm font-semibold bg-ink-2 text-white hover:bg-ink transition-colors disabled:opacity-60"
          >
            {submitting ? "Running Prediction..." : "Run Prediction"}
          </button>
        </div>
      </form>

      {error && (
        <div className="mt-4">
          <ErrorState message={error} />
        </div>
      )}

      {result && <ResultPanel result={result} />}
    </div>
  );
}
