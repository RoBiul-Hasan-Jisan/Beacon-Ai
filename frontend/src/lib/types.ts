// types.ts — shared TypeScript types mirroring the Flask API's JSON shapes.

export type ClassName = "Dropout" | "Enrolled" | "Graduate";

export interface Metadata {
  best_model_name: string;
  all_models_ranked: string[];
  n_features: number;
  class_names: ClassName[];
  trained_at: string;
  dataset_shape: [number, number];
  test_set_size: number;
  best_model_test_metrics_summary: {
    accuracy: number;
    f1_macro: number;
    roc_auc_ovr_macro: number;
    mcc: number;
  };
}

export interface ModelMetrics {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  f1_weighted: number;
  roc_auc_ovr_macro: number;
  mcc: number;
  cv_f1_macro_mean: number;
  cv_f1_macro_std: number;
  cv_f1_macro_scores: number[];
  best_params: Record<string, unknown>;
  training_time_seconds: number;
}

export type ModelComparison = Record<string, ModelMetrics>;

export interface DashboardData {
  metadata: Metadata;
  best_metrics: ModelMetrics;
  target_distribution: Record<string, number>;
  model_comparison: ModelComparison;
  class_names: ClassName[];
}

export interface FeatureImportanceEntry {
  feature: string;
  importance: number;
}

export interface AnalyticsData {
  metadata: Metadata;
  model_comparison: ModelComparison;
  global_importance: FeatureImportanceEntry[];
  class_names: ClassName[];
  eda_summary: {
    n_samples: number;
    n_features: number;
    missing_values_total: number;
    target_distribution: Record<string, number>;
  };
}

export type FormFieldType = "number" | "select";

export interface FormField {
  name: string;
  label?: string;
  type: FormFieldType;
  default: number;
  min?: number;
  max?: number;
  step?: number;
  help?: string;
  group: string;
  options?: [number, string][];
}

export interface FormSchema {
  fields: FormField[];
  groups: string[];
  feature_descriptions: Record<string, string>;
}

export interface Contribution {
  feature: string;
  description: string;
  shap_value: number;
  direction: "increases" | "decreases";
  raw_value: number;
}

export interface Recommendation {
  category: string;
  priority: "High" | "Medium" | "Low";
  title: string;
  detail: string;
}

export interface PredictionResult {
  id: string;
  prediction: ClassName;
  confidence: number;
  probabilities: Record<ClassName, number>;
  risk_score: number;
  risk_band: string;
  risk_band_class: "danger" | "warning" | "success";
  contributions: Contribution[];
  narrative: string;
  recommendations: Recommendation[];
  raw_form: Record<string, number>;
  model_name: string;
  warnings?: string[];
}

export interface ApiError {
  error: string;
  message: string;
}
