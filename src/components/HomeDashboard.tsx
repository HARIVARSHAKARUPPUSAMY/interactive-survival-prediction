import React, { useState } from 'react';
import { ArrowRight, Anchor, BarChart3, Users } from 'lucide-react';
import type { ModelSummaryResponse } from '../types/ml';

interface HomeDashboardProps {
  summary: ModelSummaryResponse;
  onStartPrediction: () => void;
  onInspectPerformance: () => void;
}

const HERO_IMAGE_URL = '/src/assets/images/titanic_hero_liner_1796654306677.jpg';

export const HomeDashboard: React.FC<HomeDashboardProps> = ({
  summary,
  onStartPrediction,
  onInspectPerformance,
}) => {
  const [imgFailed, setImgFailed] = useState(false);

  const selectedEval = summary.models[summary.selectedModel];
  const { eda } = summary;

  return (
    <div className="space-y-8">
      {/* Hero Split */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 sm:p-8 flex flex-col justify-between gap-6">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-slate-500">
              <span>RMS Titanic Manifest</span>
              <span aria-hidden="true">·</span>
              <span>April 1912</span>
              <span aria-hidden="true">·</span>
              <span>Supervised Classification</span>
            </div>

            <div className="space-y-2">
              <h1
                className="text-3xl sm:text-4xl font-bold tracking-tight text-[#0B1F3A]"
                style={{ textWrap: 'balance' }}
              >
                Titanic Survival Prediction
              </h1>
              <p className="text-base sm:text-lg font-medium text-[#1D4ED8]">
                Machine Learning Based Survival Analysis
              </p>
            </div>

            <p className="text-sm sm:text-base text-slate-600 leading-relaxed max-w-2xl">
              Explore how passenger demographics, ticket class, fare tier, family size, and
              embarkation port shaped survival odds aboard the RMS Titanic. Enter any passenger
              profile to compute real-time survival probabilities from a leak-free classification
              pipeline trained on historical manifest data.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              type="button"
              onClick={onStartPrediction}
              className="inline-flex items-center gap-2 px-5 py-2.5 bg-[#0B1F3A] text-white text-sm font-semibold rounded-lg hover:bg-[#163561] transition-colors cursor-pointer whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8]"
            >
              <span>Start Prediction</span>
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={onInspectPerformance}
              className="inline-flex items-center gap-2 px-4 py-2.5 bg-white border border-slate-200 text-[#0B1F3A] text-sm font-medium rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8]"
            >
              <BarChart3 className="w-4 h-4 text-slate-600" />
              <span>View Model Metrics</span>
            </button>
          </div>
        </div>

        {/* Titanic Visual Card */}
        <div className="lg:col-span-5 relative overflow-hidden rounded-xl border border-slate-200 bg-[#0B1F3A] min-h-[260px]">
          {!imgFailed ? (
            <img
              src={HERO_IMAGE_URL}
              alt="RMS Titanic ocean liner sailing across calm North Atlantic waters at dusk"
              referrerPolicy="no-referrer"
              onError={() => setImgFailed(true)}
              className="w-full h-full lg:h-full object-cover"
            />
          ) : (
            <div className="w-full h-full flex flex-col items-center justify-center p-8 text-white bg-gradient-to-br from-[#0B1F3A] via-[#132D52] to-[#1E3A6E]">
              <Anchor className="w-12 h-12 text-slate-300 mb-3" />
              <p className="text-base font-semibold">RMS Titanic · 1912</p>
              <p className="text-xs text-slate-300 mt-1">North Atlantic Passenger Manifest</p>
            </div>
          )}
          <div className="absolute inset-0 bg-gradient-to-t from-[#0B1F3A]/90 via-[#0B1F3A]/20 to-transparent pointer-events-none" />
          <div className="absolute bottom-0 left-0 right-0 p-5 text-white">
            <p className="text-sm font-semibold">Historical Passenger Manifest</p>
            <div className="flex items-center gap-2 text-xs text-slate-200 mt-1 tabular-nums">
              <span>{eda.totalPassengers} Total Passengers</span>
              <span aria-hidden="true">·</span>
              <span>{(eda.overallSurvivalRate * 100).toFixed(1)}% Historical Survival</span>
            </div>
          </div>
        </div>
      </section>

      {/* 4-Column KPI Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Training Dataset Size</p>
          <p className="text-2xl font-bold text-[#0B1F3A] mt-1 font-mono tabular-nums">
            {eda.trainSamples}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            {eda.totalPassengers} total · {eda.testSamples} held-out test
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Selected Best Model</p>
          <p className="text-2xl font-bold text-[#0B1F3A] mt-1 truncate">
            {summary.selectedModel}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            Compared vs. 3 classifiers
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Held-Out Test Accuracy</p>
          <p className="text-2xl font-bold text-[#0B1F3A] mt-1 font-mono tabular-nums">
            {(selectedEval.accuracy * 100).toFixed(1)}%
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            F1-Score: {(selectedEval.f1Score * 100).toFixed(1)}%
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Test Set ROC-AUC</p>
          <p className="text-2xl font-bold text-[#0B1F3A] mt-1 font-mono tabular-nums">
            {selectedEval.rocAuc.toFixed(3)}
          </p>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            Precision: {(selectedEval.precision * 100).toFixed(1)}%
          </p>
        </div>
      </section>

      {/* Exploratory Data Analysis Insights from Real Dataset */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-[#0B1F3A]">
                Survival Rate by Passenger Class
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Computed directly from {eda.totalPassengers} manifest records
              </p>
            </div>
            <Users className="w-4 h-4 text-slate-400 shrink-0" />
          </div>

          <div className="space-y-4">
            {eda.survivalByClass.map((item) => {
              const pct = (item.rate * 100).toFixed(1);
              return (
                <div key={item.pclass} className="space-y-1.5">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium text-[#0B1F3A]">{item.label}</span>
                    <span className="font-mono text-xs text-slate-600 tabular-nums">
                      {item.survived}/{item.total} survived ({pct}%)
                    </span>
                  </div>
                  <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${item.rate * 100}%`,
                        backgroundColor:
                          item.pclass === 1 ? '#0B1F3A' : item.pclass === 2 ? '#1D4ED8' : '#64748B',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-[#0B1F3A]">
              Survival Rate by Gender & Embarkation Port
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Historical evacuation patterns observed in training data
            </p>
          </div>

          <div className="space-y-4">
            {eda.survivalBySex.map((item) => {
              const pct = (item.rate * 100).toFixed(1);
              return (
                <div key={item.sex} className="space-y-1.5">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium text-[#0B1F3A]">{item.label}</span>
                    <span className="font-mono text-xs text-slate-600 tabular-nums">
                      {item.survived}/{item.total} survived ({pct}%)
                    </span>
                  </div>
                  <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${item.rate * 100}%`,
                        backgroundColor: item.sex === 'female' ? '#16A34A' : '#475569',
                      }}
                    />
                  </div>
                </div>
              );
            })}

            <div className="pt-2 border-t border-slate-100 grid grid-cols-3 gap-3">
              {eda.survivalByEmbarked.map((port) => (
                <div key={port.embarked} className="pt-1">
                  <p className="text-xs text-slate-500">{port.label}</p>
                  <p className="text-sm font-semibold font-mono text-[#0B1F3A] tabular-nums mt-0.5">
                    {(port.rate * 100).toFixed(1)}%
                  </p>
                  <p className="text-xs text-slate-400 tabular-nums">{port.total} aboard</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
