import React, { useEffect, useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import type { DeliverableFile, ModelSummaryResponse } from '../types/ml';

interface AboutProjectProps {
  summary: ModelSummaryResponse;
}

export const AboutProject: React.FC<AboutProjectProps> = ({ summary }) => {
  const [files, setFiles] = useState<DeliverableFile[]>([]);
  const [activeFile, setActiveFile] = useState<string>('app.py');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    fetch('/api/deliverables')
      .then((res) => (res.ok ? res.json() : { files: [] }))
      .then((data) => {
        if (Array.isArray(data.files) && data.files.length > 0) {
          setFiles(data.files);
          setActiveFile(data.files[0].name);
        }
      })
      .catch(() => {
        setFiles([]);
      });
  }, []);

  const currentFile = files.find((f) => f.name === activeFile) || files[0];

  const handleCopy = async () => {
    if (!currentFile) return;
    await navigator.clipboard.writeText(currentFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    if (!currentFile) return;
    const blob = new Blob([currentFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = currentFile.name;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#0B1F3A]">
          About Project
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Architecture, Machine Learning methodology, limitations, and Python/Streamlit source deliverables.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="text-base font-semibold text-[#0B1F3A]">Project Overview</h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Titanic Survival Prediction is an end-to-end supervised Machine Learning application
            built to demonstrate historical manifest modeling. It processes raw passenger records
            through a leak-free preprocessing pipeline and delivers real-time classification results
            with transparent probability scores and model evaluation metrics.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="text-base font-semibold text-[#0B1F3A]">Problem Statement</h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            On April 15, 1912, more than 1,500 of the 2,224 passengers and crew perished when the RMS
            Titanic sank. Given a passenger&apos;s ticket class, gender, age, fare, family members
            aboard, and embarkation port, can a supervised classifier accurately estimate survival
            likelihood?
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="text-base font-semibold text-[#0B1F3A]">
            Proposed Solution & Machine Learning Algorithm
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            The dataset ({summary.eda.totalPassengers} labeled rows) is split into an 80% training set
            ({summary.eda.trainSamples} rows) and a 20% stratified test set ({summary.eda.testSamples}{' '}
            rows) prior to any transformation to prevent data leakage. Median numeric imputation,
            standard scaling, and one-hot categorical encoding are fitted strictly on the training
            data. A Decision Tree Classifier baseline is benchmarked against Logistic Regression and
            a Random Forest ensemble, selecting{' '}
            <span className="font-semibold text-[#0B1F3A]">{summary.selectedModel}</span> as the
            top-performing model.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="text-base font-semibold text-[#0B1F3A]">
            Technologies Used & Limitations
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            <strong>Python Stack:</strong> Python 3.11, Streamlit, Scikit-learn, Pandas, NumPy,
            Joblib (<code className="font-mono text-xs">model.joblib</code>), and Plotly.{' '}
            <strong>Interactive Web Runtime:</strong> TypeScript, React, Tailwind CSS, and Express
            executing live training and inference over <code className="font-mono text-xs">titanic.csv</code>.
          </p>
          <p className="text-sm text-slate-600 leading-relaxed">
            <strong>Limitations:</strong> Historical manifest records contain missing ages (
            {summary.eda.missingValues.Age} imputed rows) and reflect 1912 evacuation dynamics rather
            than modern maritime safety protocols. Predictions represent statistical probabilities,
            not deterministic guarantees.
          </p>
        </div>
      </div>

      {/* Python / Streamlit Deliverable Explorer */}
      {files.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-[#0B1F3A]">
                Python & Streamlit Deliverable Files
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Ready for GitHub and free Streamlit Community Cloud deployment (located in{' '}
                <code className="font-mono">titanic-survival-prediction/</code>)
              </p>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#0B1F3A] bg-white border border-slate-200 rounded-lg hover:bg-slate-50 cursor-pointer whitespace-nowrap"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Copied' : 'Copy Code'}</span>
              </button>
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-[#0B1F3A] rounded-lg hover:bg-[#163561] cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download {currentFile?.name}</span>
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg w-fit">
            {files.map((file) => (
              <button
                key={file.name}
                type="button"
                onClick={() => setActiveFile(file.name)}
                className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                  activeFile === file.name
                    ? 'bg-white text-[#0B1F3A] shadow-sm'
                    : 'text-slate-600 hover:text-[#0B1F3A]'
                }`}
              >
                {file.name}
              </button>
            ))}
          </div>

          {currentFile && (
            <pre className="p-4 bg-[#0B1F3A] text-slate-100 rounded-lg text-xs font-mono overflow-x-auto max-h-96 leading-relaxed">
              <code>{currentFile.content}</code>
            </pre>
          )}
        </section>
      )}
    </div>
  );
};
