import React, { useState } from 'react';
import type { ModelSummaryResponse } from '../types/ml';

interface ModelPerformanceProps {
  summary: ModelSummaryResponse;
}

export const ModelPerformance: React.FC<ModelPerformanceProps> = ({ summary }) => {
  const modelNames = Object.keys(summary.models);
  const [activeModel, setActiveModel] = useState<string>(summary.selectedModel);
  const evaluation = summary.models[activeModel] || summary.models[summary.selectedModel];

  const [[tn, fp], [fn, tp]] = evaluation.confusionMatrix;
  const totalTest = tn + fp + fn + tp;

  // Build SVG path for ROC Curve
  const chartW = 420;
  const chartH = 260;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const rocPoints = evaluation.rocCurve
    .map((pt) => {
      const x = padL + pt.fpr * plotW;
      const y = padT + (1 - pt.tpr) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const areaPath =
    evaluation.rocCurve.length > 0
      ? `M ${padL},${padT + plotH} ` +
        evaluation.rocCurve
          .map((pt) => {
            const x = padL + pt.fpr * plotW;
            const y = padT + (1 - pt.tpr) * plotH;
            return `L ${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(' ') +
        ` L ${padL + plotW},${padT + plotH} Z`
      : '';

  return (
    <div className="space-y-6">
      {/* Header + Model Switcher */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#0B1F3A]">
            Model Performance
          </h1>
          <p className="text-sm text-slate-600 mt-1 tabular-nums">
            Real evaluation on {summary.eda.testSamples} held-out test passengers (20% stratified split)
          </p>
        </div>

        <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start">
          {modelNames.map((name) => {
            const isSelected = name === summary.selectedModel;
            return (
              <button
                key={name}
                type="button"
                onClick={() => setActiveModel(name)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  activeModel === name
                    ? 'bg-[#0B1F3A] text-white shadow-sm'
                    : 'text-slate-600 hover:text-[#0B1F3A]'
                }`}
              >
                {name}
                {isSelected ? ' (Selected)' : ''}
              </button>
            );
          })}
        </div>
      </div>

      {/* 5 Core Evaluation Metrics */}
      <section className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Accuracy</p>
          <p className="text-2xl font-bold font-mono text-[#0B1F3A] tabular-nums mt-1">
            {(evaluation.accuracy * 100).toFixed(2)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Precision (Survived)</p>
          <p className="text-2xl font-bold font-mono text-[#0B1F3A] tabular-nums mt-1">
            {(evaluation.precision * 100).toFixed(2)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Recall (Survived)</p>
          <p className="text-2xl font-bold font-mono text-[#0B1F3A] tabular-nums mt-1">
            {(evaluation.recall * 100).toFixed(2)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">F1-Score</p>
          <p className="text-2xl font-bold font-mono text-[#0B1F3A] tabular-nums mt-1">
            {(evaluation.f1Score * 100).toFixed(2)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5 col-span-2 sm:col-span-1">
          <p className="text-xs font-medium text-slate-500">ROC-AUC</p>
          <p className="text-2xl font-bold font-mono text-[#1D4ED8] tabular-nums mt-1">
            {evaluation.rocAuc.toFixed(4)}
          </p>
        </div>
      </section>

      {/* Confusion Matrix + ROC Curve */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Confusion Matrix */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-[#0B1F3A]">Confusion Matrix</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Actual manifest outcomes vs. {evaluation.name} predictions ({totalTest} test samples)
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center items-center pt-2">
            <div />
            <div className="text-xs font-semibold text-slate-500 pb-1">
              Predicted: Did Not Survive
            </div>
            <div className="text-xs font-semibold text-slate-500 pb-1">
              Predicted: Survived
            </div>

            <div className="text-xs font-semibold text-slate-500 text-right pr-3">
              Actual: Did Not Survive
            </div>
            <div className="p-4 rounded-lg bg-[#0B1F3A] text-white">
              <p className="text-xs text-slate-300">True Negative</p>
              <p className="text-2xl font-bold font-mono tabular-nums mt-1">{tn}</p>
              <p className="text-xs text-slate-300 font-mono tabular-nums mt-0.5">
                {((tn / totalTest) * 100).toFixed(1)}%
              </p>
            </div>
            <div className="p-4 rounded-lg bg-slate-100 text-[#0B1F3A]">
              <p className="text-xs text-slate-500">False Positive</p>
              <p className="text-2xl font-bold font-mono tabular-nums mt-1">{fp}</p>
              <p className="text-xs text-slate-500 font-mono tabular-nums mt-0.5">
                {((fp / totalTest) * 100).toFixed(1)}%
              </p>
            </div>

            <div className="text-xs font-semibold text-slate-500 text-right pr-3">
              Actual: Survived
            </div>
            <div className="p-4 rounded-lg bg-slate-100 text-[#0B1F3A]">
              <p className="text-xs text-slate-500">False Negative</p>
              <p className="text-2xl font-bold font-mono tabular-nums mt-1">{fn}</p>
              <p className="text-xs text-slate-500 font-mono tabular-nums mt-0.5">
                {((fn / totalTest) * 100).toFixed(1)}%
              </p>
            </div>
            <div className="p-4 rounded-lg bg-[#1D4ED8] text-white">
              <p className="text-xs text-blue-100">True Positive</p>
              <p className="text-2xl font-bold font-mono tabular-nums mt-1">{tp}</p>
              <p className="text-xs text-blue-100 font-mono tabular-nums mt-0.5">
                {((tp / totalTest) * 100).toFixed(1)}%
              </p>
            </div>
          </div>
        </div>

        {/* ROC Curve */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-[#0B1F3A]">ROC Curve</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                True Positive Rate vs. False Positive Rate across classification thresholds
              </p>
            </div>
            <span className="font-mono text-xs font-semibold text-[#1D4ED8] tabular-nums shrink-0">
              AUC = {evaluation.rocAuc.toFixed(4)}
            </span>
          </div>

          <div className="w-full">
            <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto">
              {/* Grid lines */}
              {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
                const y = padT + (1 - tick) * plotH;
                const x = padL + tick * plotW;
                return (
                  <g key={tick}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={padL + plotW}
                      y2={y}
                      stroke="#E2E8F0"
                      strokeWidth="1"
                    />
                    <text
                      x={padL - 8}
                      y={y + 4}
                      textAnchor="end"
                      className="fill-slate-400 text-[10px] font-mono"
                    >
                      {tick.toFixed(2)}
                    </text>
                    <text
                      x={x}
                      y={padT + plotH + 16}
                      textAnchor="middle"
                      className="fill-slate-400 text-[10px] font-mono"
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {/* Random Chance Diagonal */}
              <line
                x1={padL}
                y1={padT + plotH}
                x2={padL + plotW}
                y2={padT}
                stroke="#94A3B8"
                strokeWidth="1.5"
                strokeDasharray="4 4"
              />

              {/* Shaded Area */}
              {areaPath && <path d={areaPath} fill="#1D4ED8" fillOpacity="0.08" />}

              {/* ROC Line */}
              <polyline
                fill="none"
                stroke="#0B1F3A"
                strokeWidth="2.5"
                strokeLinejoin="round"
                points={rocPoints}
              />

              <text
                x={padL + plotW / 2}
                y={chartH - 2}
                textAnchor="middle"
                className="fill-slate-500 text-[10px]"
              >
                False Positive Rate
              </text>
            </svg>
          </div>
        </div>
      </section>

      {/* Classification Report & Feature Importances */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-[#0B1F3A]">Classification Report</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Per-class precision, recall, F1-score, and support for {evaluation.name}
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2.5 pr-4 font-semibold">Class / Metric</th>
                  <th className="py-2.5 px-3 font-semibold text-right">Precision</th>
                  <th className="py-2.5 px-3 font-semibold text-right">Recall</th>
                  <th className="py-2.5 px-3 font-semibold text-right">F1-Score</th>
                  <th className="py-2.5 pl-3 font-semibold text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {evaluation.classificationReport.map((row) => (
                  <tr key={row.label} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pr-4 font-medium text-[#0B1F3A]">{row.label}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {row.precision.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {row.recall.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {row.f1Score.toFixed(4)}
                    </td>
                    <td className="py-2.5 pl-3 text-right font-mono tabular-nums text-slate-700">
                      {row.support}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Model Comparison Table */}
          <div className="pt-4 border-t border-slate-100 space-y-3">
            <h3 className="text-sm font-semibold text-[#0B1F3A]">
              Candidate Model Comparison
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-semibold">Model</th>
                    <th className="py-2 px-2 font-semibold text-right">Accuracy</th>
                    <th className="py-2 px-2 font-semibold text-right">Precision</th>
                    <th className="py-2 px-2 font-semibold text-right">Recall</th>
                    <th className="py-2 px-2 font-semibold text-right">F1</th>
                    <th className="py-2 pl-2 font-semibold text-right">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {modelNames.map((name) => {
                    const m = summary.models[name];
                    const isBest = name === summary.selectedModel;
                    return (
                      <tr
                        key={name}
                        className={isBest ? 'bg-slate-50 font-semibold text-[#0B1F3A]' : 'text-slate-700'}
                      >
                        <td className="py-2 pr-3">
                          {name} {isBest ? '(Selected)' : ''}
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(m.accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(m.precision * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(m.recall * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(m.f1Score * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 pl-2 text-right font-mono tabular-nums">
                          {m.rocAuc.toFixed(3)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Feature Importances */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-[#0B1F3A]">Feature Importance</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Relative predictive weight across encoded features in {evaluation.name}
            </p>
          </div>

          <div className="space-y-3">
            {evaluation.featureImportances.slice(0, 8).map((item) => (
              <div key={item.feature} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#0B1F3A]">{item.label}</span>
                  <span className="font-mono text-slate-600 tabular-nums">
                    {(item.importance * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-[#0B1F3A] rounded-full"
                    style={{ width: `${Math.min(100, item.importance * 220)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
};
