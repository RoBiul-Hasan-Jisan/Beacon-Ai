// api.ts — thin fetch wrapper around the Flask backend API.

import type {
  DashboardData,
  AnalyticsData,
  FormSchema,
  PredictionResult,
  ApiError,
} from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:5000";

export class ApiRequestError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
    this.name = "ApiRequestError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
      cache: "no-store",
    });
  } catch {
    throw new ApiRequestError(
      "Could not reach the prediction API. Is the Flask backend running?",
      0
    );
  }

  if (!res.ok) {
    let message = `Request failed with status ${res.status}`;
    try {
      const body: ApiError = await res.json();
      message = body.message || message;
    } catch {
      // ignore parse failure, use default message
    }
    throw new ApiRequestError(message, res.status);
  }

  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; model: string; n_features: number }>("/api/health"),
  dashboard: () => request<DashboardData>("/api/dashboard"),
  analytics: () => request<AnalyticsData>("/api/analytics"),
  formSchema: () => request<FormSchema>("/api/form-schema"),
  predict: (values: Record<string, number>) =>
    request<PredictionResult>("/api/predict", {
      method: "POST",
      body: JSON.stringify(values),
    }),
  reportUrl: (id: string) => `${API_BASE_URL}/api/report/${id}.pdf`,
};
