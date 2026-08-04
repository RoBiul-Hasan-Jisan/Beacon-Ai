import type { PredictionResult } from "@/lib/types";
import { Card, SectionTitle } from "./Card";
import { Badge } from "./Badge";
import { RiskGauge } from "./RiskGauge";
import { ProbabilityBars } from "./ProbabilityBars";
import { ContributionBars } from "./ContributionBars";
import { RecommendationList } from "./RecommendationList";
import { Download } from "lucide-react";
import { api } from "@/lib/api";

export function ResultPanel({ result }: { result: PredictionResult }) {
  return (
    <div className="mt-11">
      <SectionTitle index="→">Prediction Result</SectionTitle>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4.5 mb-6">
        <Card className="text-center flex flex-col items-center justify-center">
          <div className="text-[11.5px] uppercase tracking-wide text-text-muted font-semibold mb-3.5">
            Predicted Outcome
          </div>
          <Badge variant={result.prediction} className="text-[15px] px-4.5 py-2">
            {result.prediction}
          </Badge>
          <div className="text-[12.5px] text-text-muted mt-3">
            Confidence: {result.confidence}%
          </div>
        </Card>

        <Card className="flex flex-col items-center justify-center">
          <div className="text-[11.5px] uppercase tracking-wide text-text-muted font-semibold mb-2 text-center">
            Risk Score
          </div>
          <RiskGauge
            score={result.risk_score}
            bandClass={result.risk_band_class}
            bandLabel={result.risk_band}
          />
        </Card>

        <Card>
          <div className="text-[11.5px] uppercase tracking-wide text-text-muted font-semibold">
            Class Probabilities
          </div>
          <ProbabilityBars probabilities={result.probabilities} />
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
        <Card>
          <SectionTitle index="01">SHAP Explanation</SectionTitle>
          <div className="bg-[#FCFBF8] border-l-[3px] border-brass px-4.5 py-4 rounded-md text-[13.5px] leading-relaxed mb-5 whitespace-pre-line">
            {result.narrative.replace(/\*\*/g, "")}
          </div>
          <ContributionBars contributions={result.contributions} />
        </Card>

        <Card>
          <SectionTitle index="02">Recommended Interventions</SectionTitle>
          <RecommendationList recommendations={result.recommendations} />
        </Card>
      </div>

      <a
        href={api.reportUrl(result.id)}
        className="inline-flex items-center gap-2 bg-brass text-white px-4.5 py-2.5 rounded-lg text-[13.5px] font-semibold hover:bg-[#9a7847] transition-colors"
      >
        <Download size={16} /> Download PDF Report
      </a>
    </div>
  );
}
