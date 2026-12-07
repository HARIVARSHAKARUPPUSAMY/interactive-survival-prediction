import React, { useEffect, useState } from 'react';
import {
  Anchor,
  BarChart3,
  ClipboardList,
  Compass,
  FileCheck2,
  Info,
  Menu,
  X,
} from 'lucide-react';
import { AboutProject } from './components/AboutProject';
import { HomeDashboard } from './components/HomeDashboard';
import { ModelPerformance } from './components/ModelPerformance';
import { PassengerForm } from './components/PassengerForm';
import { PredictionResults } from './components/PredictionResults';
import type {
  ModelSummaryResponse,
  PageId,
  PassengerInput,
  PredictionResponse,
} from './types/ml';

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: React.FC<{ className?: string }> }> = [
  { id: 'home', label: 'Home Dashboard', icon: Compass },
  { id: 'passenger', label: 'Passenger Information', icon: ClipboardList },
  { id: 'results', label: 'Prediction Results', icon: FileCheck2 },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'about', label: 'About Project', icon: Info },
];

const DEFAULT_PASSENGER_INPUT: PassengerInput = {
  pclass: 1,
  sex: 'female',
  age: 29,
  fare: 32.2,
  sibsp: 0,
  parch: 0,
  embarked: 'S',
};

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('home');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [summary, setSummary] = useState<ModelSummaryResponse | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(true);
  const [summaryError, setSummaryError] = useState<string | null>(null);

  const [lastInput, setLastInput] = useState<PassengerInput>(DEFAULT_PASSENGER_INPUT);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  const loadSummary = () => {
    setSummaryLoading(true);
    setSummaryError(null);
    fetch('/api/model/summary')
      .then(async (res) => {
        if (!res.ok) {
          throw new Error('Failed to load model evaluation summary.');
        }
        return res.json();
      })
      .then((data: ModelSummaryResponse) => {
        setSummary(data);
        setSummaryLoading(false);
      })
      .catch(() => {
        setSummaryError(
          'The trained classification model could not be loaded. Please refresh or verify the dataset.'
        );
        setSummaryLoading(false);
      });
  };

  useEffect(() => {
    loadSummary();
  }, []);

  const handleNavigate = (page: PageId) => {
    setActivePage(page);
    setMobileNavOpen(false);
  };

  const handlePredict = async (input: PassengerInput) => {
    setPredicting(true);
    setPredictError(null);
    setLastInput(input);

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(input),
      });
      const payload = await res.json();
      if (!res.ok) {
        setPredictError(payload.error || 'Unable to process prediction request.');
        setPredicting(false);
        return;
      }
      setPrediction(payload as PredictionResponse);
      setPredicting(false);
      setActivePage('results');
    } catch {
      setPredictError('Unable to reach the prediction service. Please try again.');
      setPredicting(false);
    }
  };

  const handleResetPrediction = () => {
    setPrediction(null);
    setPredictError(null);
    setActivePage('passenger');
  };

  const activeNavTitle = NAV_ITEMS.find((item) => item.id === activePage)?.label || 'Home Dashboard';

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-[#0B1F3A]">
      {/* Mobile Sidebar Backdrop */}
      {mobileNavOpen && (
        <div
          className="fixed inset-0 bg-[#0B1F3A]/40 z-30 lg:hidden"
          onClick={() => setMobileNavOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar Navigation */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 bg-[#0B1F3A] text-white flex flex-col justify-between transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileNavOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div>
          {/* Brand Zone */}
          <div className="px-6 py-5 border-b border-white/10 flex items-center justify-between">
            <button
              type="button"
              onClick={() => handleNavigate('home')}
              className="flex items-center gap-2.5 text-left cursor-pointer"
            >
              <Anchor className="w-5 h-5 text-blue-300 shrink-0" />
              <span className="font-display text-base font-bold tracking-tight whitespace-nowrap">
                Titanic Survival
              </span>
            </button>
            <button
              type="button"
              onClick={() => setMobileNavOpen(false)}
              className="lg:hidden p-1 text-slate-300 hover:text-white cursor-pointer"
              aria-label="Close navigation menu"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          {/* Nav Links */}
          <nav aria-label="Primary Navigation" className="p-4 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigate(item.id)}
                  className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                    isActive
                      ? 'bg-white/15 text-white'
                      : 'text-slate-300 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Quiet Dataset Summary */}
        <div className="p-5 border-t border-white/10 text-xs text-slate-300 space-y-1">
          <p className="font-medium text-white">Manifest Dataset</p>
          <p className="tabular-nums">
            {summary ? `${summary.eda.totalPassengers} labeled passengers` : 'Loading manifest...'}
          </p>
          <p className="text-slate-400">
            {summary ? `Active: ${summary.selectedModel}` : 'Training pipeline'}
          </p>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb on left, 1 primary CTA on right */}
        <header className="bg-white border-b border-slate-200 px-4 sm:px-6 lg:px-8 py-3.5 flex items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 -ml-2 text-[#0B1F3A] hover:bg-slate-100 rounded-lg cursor-pointer"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-slate-400 hidden sm:inline whitespace-nowrap">
                Titanic Survival Prediction
              </span>
              <span className="text-slate-300 hidden sm:inline" aria-hidden="true">
                /
              </span>
              <span className="font-semibold text-[#0B1F3A] truncate">{activeNavTitle}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => handleNavigate('passenger')}
            className="px-4 py-2 bg-[#0B1F3A] text-white text-xs sm:text-sm font-semibold rounded-lg hover:bg-[#163561] transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            {prediction ? 'New Prediction' : 'Start Prediction'}
          </button>
        </header>

        {/* Viewport Content */}
        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 lg:py-8 max-w-6xl w-full mx-auto">
          {summaryLoading && (
            <div className="space-y-6 animate-pulse">
              <div className="h-56 bg-white border border-slate-200 rounded-xl" />
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="h-24 bg-white border border-slate-200 rounded-xl" />
                <div className="h-24 bg-white border border-slate-200 rounded-xl" />
                <div className="h-24 bg-white border border-slate-200 rounded-xl" />
                <div className="h-24 bg-white border border-slate-200 rounded-xl" />
              </div>
            </div>
          )}

          {!summaryLoading && summaryError && (
            <div className="bg-white border border-red-200 rounded-xl p-8 text-center space-y-4">
              <h2 className="text-lg font-bold text-[#0B1F3A]">Model Initialization Error</h2>
              <p className="text-sm text-slate-600 max-w-md mx-auto">{summaryError}</p>
              <button
                type="button"
                onClick={loadSummary}
                className="px-4 py-2 bg-[#0B1F3A] text-white text-sm font-semibold rounded-lg hover:bg-[#163561] cursor-pointer"
              >
                Retry Loading Model
              </button>
            </div>
          )}

          {!summaryLoading && !summaryError && summary && (
            <>
              {activePage === 'home' && (
                <HomeDashboard
                  summary={summary}
                  onStartPrediction={() => handleNavigate('passenger')}
                  onInspectPerformance={() => handleNavigate('performance')}
                />
              )}

              {activePage === 'passenger' && (
                <PassengerForm
                  initialInput={lastInput}
                  isSubmitting={predicting}
                  serverError={predictError}
                  onPredict={handlePredict}
                />
              )}

              {activePage === 'results' && (
                <PredictionResults
                  result={prediction}
                  onGoToForm={() => handleNavigate('passenger')}
                  onReset={handleResetPrediction}
                />
              )}

              {activePage === 'performance' && <ModelPerformance summary={summary} />}

              {activePage === 'about' && <AboutProject summary={summary} />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
