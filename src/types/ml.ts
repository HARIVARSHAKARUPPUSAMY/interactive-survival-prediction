export type PageId =
  | 'home'
  | 'passenger'
  | 'results'
  | 'performance'
  | 'about';

export interface PassengerInput {
  pclass: 1 | 2 | 3;
  sex: 'female' | 'male';
  age: number;
  fare: number;
  sibsp: number;
  parch: number;
  embarked: 'S' | 'C' | 'Q';
}

export interface ClassificationReportRow {
  label: string;
  precision: number;
  recall: number;
  f1Score: number;
  support: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importance: number;
}

export interface ModelEvaluation {
  name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  rocAuc: number;
  supportsPredictProba: boolean;
  confusionMatrix: [[number, number], [number, number]];
  classificationReport: ClassificationReportRow[];
  rocCurve: RocPoint[];
  featureImportances: FeatureImportanceItem[];
}

export interface EdaSummary {
  totalPassengers: number;
  trainSamples: number;
  testSamples: number;
  survivedCount: number;
  notSurvivedCount: number;
  overallSurvivalRate: number;
  missingValues: Record<string, number>;
  survivalByClass: Array<{ pclass: number; label: string; total: number; survived: number; rate: number }>;
  survivalBySex: Array<{ sex: string; label: string; total: number; survived: number; rate: number }>;
  survivalByEmbarked: Array<{ embarked: string; label: string; total: number; survived: number; rate: number }>;
  ageGroups: Array<{ group: string; total: number; survived: number; rate: number }>;
}

export interface ModelSummaryResponse {
  selectedModel: string;
  featureColumns: string[];
  eda: EdaSummary;
  models: Record<string, ModelEvaluation>;
}

export interface FeatureFactor {
  feature: string;
  valueLabel: string;
  probabilityDelta: number;
  direction: 'positive' | 'negative' | 'neutral';
  explanation: string;
}

export interface PredictionResponse {
  modelName: string;
  survived: boolean;
  survivalProbability: number;
  nonSurvivalProbability: number;
  input: PassengerInput;
  factors: FeatureFactor[];
  summaryText: string;
}

export interface DeliverableFile {
  name: string;
  content: string;
}
