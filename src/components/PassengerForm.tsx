import React, { useState } from 'react';
import { AlertCircle, ArrowRight, RotateCcw } from 'lucide-react';
import type { PassengerInput } from '../types/ml';

interface PassengerFormProps {
  initialInput: PassengerInput;
  isSubmitting: boolean;
  serverError: string | null;
  onPredict: (input: PassengerInput) => void;
}

const PRESETS: Array<{ label: string; values: PassengerInput }> = [
  {
    label: '1st Class Woman (Southampton)',
    values: { pclass: 1, sex: 'female', age: 35, fare: 82.5, sibsp: 1, parch: 0, embarked: 'S' },
  },
  {
    label: '3rd Class Man (Southampton)',
    values: { pclass: 3, sex: 'male', age: 24, fare: 7.85, sibsp: 0, parch: 0, embarked: 'S' },
  },
  {
    label: '2nd Class Child (Cherbourg)',
    values: { pclass: 2, sex: 'female', age: 6, fare: 26.0, sibsp: 1, parch: 2, embarked: 'C' },
  },
];

export const PassengerForm: React.FC<PassengerFormProps> = ({
  initialInput,
  isSubmitting,
  serverError,
  onPredict,
}) => {
  const [form, setForm] = useState<PassengerInput>(initialInput);
  const [validationError, setValidationError] = useState<string | null>(null);

  const handleResetForm = () => {
    setForm({
      pclass: 1,
      sex: 'female',
      age: 29,
      fare: 32.2,
      sibsp: 0,
      parch: 0,
      embarked: 'S',
    });
    setValidationError(null);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setValidationError(null);

    if (Number.isNaN(form.age) || form.age < 1 || form.age > 80) {
      setValidationError('Age must be between 1 and 80 years.');
      return;
    }
    if (Number.isNaN(form.fare) || form.fare < 0 || form.fare > 1000) {
      setValidationError('Ticket Fare must be a non-negative amount between £0 and £1000.');
      return;
    }
    if (!Number.isInteger(form.sibsp) || form.sibsp < 0 || form.sibsp > 15) {
      setValidationError('Siblings / Spouses aboard must be a non-negative whole number.');
      return;
    }
    if (!Number.isInteger(form.parch) || form.parch < 0 || form.parch > 15) {
      setValidationError('Parents / Children aboard must be a non-negative whole number.');
      return;
    }

    onPredict(form);
  };

  const activeError = validationError || serverError;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#0B1F3A]">
            Passenger Information
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Provide passenger manifest details to compute a real-time survival prediction.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-slate-500 mr-1">Sample profiles:</span>
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => {
                setForm(preset.values);
                setValidationError(null);
              }}
              className="px-2.5 py-1.5 text-xs font-medium text-[#0B1F3A] bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {activeError && (
        <div
          role="alert"
          className="flex items-start gap-3 p-4 bg-red-50 border border-red-200 rounded-xl text-sm text-red-800"
        >
          <AlertCircle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Input Validation Notice</p>
            <p className="mt-0.5">{activeError}</p>
          </div>
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-8"
      >
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Column: Class, Gender, Age */}
          <div className="space-y-6">
            <div>
              <label className="block text-sm font-semibold text-[#0B1F3A] mb-2">
                1. Passenger Class
              </label>
              <div className="grid grid-cols-3 gap-2 p-1 bg-slate-100 rounded-lg">
                {(
                  [
                    { val: 1, label: 'First (1st)' },
                    { val: 2, label: 'Second (2nd)' },
                    { val: 3, label: 'Third (3rd)' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => setForm({ ...form, pclass: opt.val })}
                    className={`py-2.5 px-3 text-xs sm:text-sm font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                      form.pclass === opt.val
                        ? 'bg-[#0B1F3A] text-white shadow-sm'
                        : 'text-slate-600 hover:text-[#0B1F3A]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <p className="text-xs text-slate-500 mt-1.5">
                Upper-deck First Class cabins vs. Middle or Lower Steerage decks.
              </p>
            </div>

            <div>
              <label className="block text-sm font-semibold text-[#0B1F3A] mb-2">
                2. Gender
              </label>
              <div className="grid grid-cols-2 gap-2 p-1 bg-slate-100 rounded-lg">
                {(
                  [
                    { val: 'female', label: 'Female' },
                    { val: 'male', label: 'Male' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => setForm({ ...form, sex: opt.val })}
                    className={`py-2.5 px-4 text-sm font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                      form.sex === opt.val
                        ? 'bg-[#0B1F3A] text-white shadow-sm'
                        : 'text-slate-600 hover:text-[#0B1F3A]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-2">
                <label htmlFor="age-slider" className="text-sm font-semibold text-[#0B1F3A]">
                  3. Age (1 to 80 years)
                </label>
                <span className="font-mono text-sm font-semibold text-[#0B1F3A] tabular-nums">
                  {form.age} yrs
                </span>
              </div>
              <input
                id="age-slider"
                type="range"
                min={1}
                max={80}
                step={1}
                value={form.age}
                onChange={(e) => setForm({ ...form, age: Number(e.target.value) })}
                className="w-full navy-slider cursor-pointer"
              />
              <div className="flex justify-between text-xs text-slate-400 font-mono tabular-nums mt-1.5">
                <span>1</span>
                <span>20</span>
                <span>40</span>
                <span>60</span>
                <span>80</span>
              </div>
            </div>
          </div>

          {/* Right Column: Fare, SibSp, Parch, Embarked */}
          <div className="space-y-6">
            <div>
              <label htmlFor="fare-input" className="block text-sm font-semibold text-[#0B1F3A] mb-2">
                4. Ticket Fare (£ British Pounds)
              </label>
              <input
                id="fare-input"
                type="number"
                min={0}
                max={1000}
                step="0.01"
                value={Number.isNaN(form.fare) ? '' : form.fare}
                onChange={(e) => {
                  const val = e.target.value === '' ? NaN : Number(e.target.value);
                  setForm({ ...form, fare: val });
                }}
                className="w-full px-3.5 py-2.5 bg-white border border-slate-300 rounded-lg text-sm font-mono text-[#0B1F3A] tabular-nums focus:outline-none focus:border-[#0B1F3A] focus:ring-1 focus:ring-[#0B1F3A]"
                placeholder="32.20"
              />
              <p className="text-xs text-slate-500 mt-1.5">
                Historical range: £0.00 to £512.33 (median training fare ≈ £14.45).
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="sibsp-input" className="block text-sm font-semibold text-[#0B1F3A] mb-2">
                  5. Siblings / Spouses Aboard
                </label>
                <input
                  id="sibsp-input"
                  type="number"
                  min={0}
                  max={15}
                  step={1}
                  value={Number.isNaN(form.sibsp) ? '' : form.sibsp}
                  onChange={(e) => {
                    const val = e.target.value === '' ? 0 : Math.max(0, Math.floor(Number(e.target.value)));
                    setForm({ ...form, sibsp: val });
                  }}
                  className="w-full px-3.5 py-2.5 bg-white border border-slate-300 rounded-lg text-sm font-mono text-[#0B1F3A] tabular-nums focus:outline-none focus:border-[#0B1F3A] focus:ring-1 focus:ring-[#0B1F3A]"
                />
              </div>

              <div>
                <label htmlFor="parch-input" className="block text-sm font-semibold text-[#0B1F3A] mb-2">
                  6. Parents / Children Aboard
                </label>
                <input
                  id="parch-input"
                  type="number"
                  min={0}
                  max={15}
                  step={1}
                  value={Number.isNaN(form.parch) ? '' : form.parch}
                  onChange={(e) => {
                    const val = e.target.value === '' ? 0 : Math.max(0, Math.floor(Number(e.target.value)));
                    setForm({ ...form, parch: val });
                  }}
                  className="w-full px-3.5 py-2.5 bg-white border border-slate-300 rounded-lg text-sm font-mono text-[#0B1F3A] tabular-nums focus:outline-none focus:border-[#0B1F3A] focus:ring-1 focus:ring-[#0B1F3A]"
                />
              </div>
            </div>

            <div>
              <label className="block text-sm font-semibold text-[#0B1F3A] mb-2">
                7. Embarkation Port
              </label>
              <div className="grid grid-cols-3 gap-2 p-1 bg-slate-100 rounded-lg">
                {(
                  [
                    { val: 'S', label: 'Southampton' },
                    { val: 'C', label: 'Cherbourg' },
                    { val: 'Q', label: 'Queenstown' },
                  ] as const
                ).map((port) => (
                  <button
                    key={port.val}
                    type="button"
                    onClick={() => setForm({ ...form, embarked: port.val })}
                    className={`py-2.5 px-2 text-xs sm:text-sm font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap truncate ${
                      form.embarked === port.val
                        ? 'bg-[#0B1F3A] text-white shadow-sm'
                        : 'text-slate-600 hover:text-[#0B1F3A]'
                    }`}
                  >
                    {port.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="pt-6 border-t border-slate-100 flex flex-wrap items-center justify-between gap-4">
          <button
            type="button"
            onClick={handleResetForm}
            className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-600 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-4 h-4" />
            <span>Reset Fields</span>
          </button>

          <button
            type="submit"
            disabled={isSubmitting}
            className="inline-flex items-center gap-2 px-6 py-2.5 bg-[#0B1F3A] text-white text-sm font-semibold rounded-lg hover:bg-[#163561] disabled:opacity-60 transition-colors cursor-pointer whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8]"
          >
            <span>{isSubmitting ? 'Running Model...' : 'Predict Survival'}</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </form>
    </div>
  );
};
