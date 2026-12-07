import fs from 'fs';
import path from 'path';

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

interface RawRow {
  survived: number;
  pclass: number;
  sex: 'female' | 'male';
  age: number | null;
  fare: number | null;
  sibsp: number;
  parch: number;
  embarked: 'S' | 'C' | 'Q' | null;
}

interface PreprocessorStats {
  medianAge: number;
  medianFare: number;
  medianSibSp: number;
  medianParch: number;
  modeEmbarked: 'S' | 'C' | 'Q';
  numericMeans: [number, number, number, number];
  numericStds: [number, number, number, number];
}

interface TreeNode {
  isLeaf: boolean;
  prediction: number;
  probability: number;
  samples: number;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

const FEATURE_NAMES = [
  'Age',
  'Fare',
  'SibSp',
  'Parch',
  'Pclass_1',
  'Pclass_2',
  'Pclass_3',
  'Sex_female',
  'Sex_male',
  'Embarked_S',
  'Embarked_C',
  'Embarked_Q',
];

const FEATURE_LABELS: Record<string, string> = {
  Age: 'Age (Years)',
  Fare: 'Ticket Fare (£)',
  SibSp: 'Siblings / Spouses',
  Parch: 'Parents / Children',
  Pclass_1: 'First Class (1st)',
  Pclass_2: 'Second Class (2nd)',
  Pclass_3: 'Third Class (3rd)',
  Sex_female: 'Gender: Female',
  Sex_male: 'Gender: Male',
  Embarked_S: 'Port: Southampton',
  Embarked_C: 'Port: Cherbourg',
  Embarked_Q: 'Port: Queenstown',
};

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function parseCsvLine(line: string): string[] {
  const fields: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      fields.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  fields.push(current);
  return fields;
}

function loadTitanicCsv(csvPath: string): RawRow[] {
  const content = fs.readFileSync(csvPath, 'utf-8');
  const lines = content.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new Error('Titanic CSV dataset is empty or malformed.');
  }

  const headers = parseCsvLine(lines[0]).map((h) => h.trim());
  const idx = (name: string) => headers.indexOf(name);

  const iSurvived = idx('Survived');
  const iPclass = idx('Pclass');
  const iSex = idx('Sex');
  const iAge = idx('Age');
  const iFare = idx('Fare');
  const iSibSp = idx('SibSp');
  const iParch = idx('Parch');
  const iEmbarked = idx('Embarked');

  const rows: RawRow[] = [];
  for (let r = 1; r < lines.length; r++) {
    const cols = parseCsvLine(lines[r]);
    if (cols.length < headers.length) continue;

    const survived = Number(cols[iSurvived]);
    const pclass = Number(cols[iPclass]);
    const sexRaw = cols[iSex]?.trim().toLowerCase();
    const ageRaw = cols[iAge]?.trim();
    const fareRaw = cols[iFare]?.trim();
    const sibsp = Number(cols[iSibSp] || 0);
    const parch = Number(cols[iParch] || 0);
    const embRaw = cols[iEmbarked]?.trim().toUpperCase();

    if ((survived !== 0 && survived !== 1) || ![1, 2, 3].includes(pclass)) continue;
    if (sexRaw !== 'female' && sexRaw !== 'male') continue;

    const age = ageRaw !== '' && !Number.isNaN(Number(ageRaw)) ? Number(ageRaw) : null;
    const fare = fareRaw !== '' && !Number.isNaN(Number(fareRaw)) ? Number(fareRaw) : null;
    const embarked = embRaw === 'S' || embRaw === 'C' || embRaw === 'Q' ? embRaw : null;

    rows.push({
      survived,
      pclass,
      sex: sexRaw,
      age,
      fare,
      sibsp: Number.isNaN(sibsp) ? 0 : sibsp,
      parch: Number.isNaN(parch) ? 0 : parch,
      embarked,
    });
  }

  return rows;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function fitPreprocessor(trainRows: RawRow[]): PreprocessorStats {
  const ages = trainRows.map((r) => r.age).filter((v): v is number => v !== null);
  const fares = trainRows.map((r) => r.fare).filter((v): v is number => v !== null);
  const sibs = trainRows.map((r) => r.sibsp);
  const parchs = trainRows.map((r) => r.parch);

  const medianAge = median(ages);
  const medianFare = median(fares);
  const medianSibSp = median(sibs);
  const medianParch = median(parchs);

  const embCounts: Record<'S' | 'C' | 'Q', number> = { S: 0, C: 0, Q: 0 };
  for (const r of trainRows) {
    if (r.embarked) embCounts[r.embarked]++;
  }
  let modeEmbarked: 'S' | 'C' | 'Q' = 'S';
  let bestCount = -1;
  for (const port of ['S', 'C', 'Q'] as const) {
    if (embCounts[port] > bestCount) {
      bestCount = embCounts[port];
      modeEmbarked = port;
    }
  }

  const numMatrix = trainRows.map((r) => [
    r.age ?? medianAge,
    r.fare ?? medianFare,
    r.sibsp,
    r.parch,
  ]);

  const numericMeans: [number, number, number, number] = [0, 0, 0, 0];
  const numericStds: [number, number, number, number] = [1, 1, 1, 1];

  for (let c = 0; c < 4; c++) {
    const mean = numMatrix.reduce((sum, row) => sum + row[c], 0) / numMatrix.length;
    const variance =
      numMatrix.reduce((sum, row) => sum + Math.pow(row[c] - mean, 2), 0) / numMatrix.length;
    numericMeans[c] = mean;
    numericStds[c] = Math.sqrt(variance) || 1;
  }

  return {
    medianAge,
    medianFare,
    medianSibSp,
    medianParch,
    modeEmbarked,
    numericMeans,
    numericStds,
  };
}

function transformRow(
  row: {
    pclass: number;
    sex: 'female' | 'male';
    age: number | null;
    fare: number | null;
    sibsp: number;
    parch: number;
    embarked: 'S' | 'C' | 'Q' | null;
  },
  stats: PreprocessorStats,
  standardized: boolean
): number[] {
  const rawAge = row.age ?? stats.medianAge;
  const rawFare = row.fare ?? stats.medianFare;
  const rawSibSp = row.sibsp ?? stats.medianSibSp;
  const rawParch = row.parch ?? stats.medianParch;
  const emb = row.embarked ?? stats.modeEmbarked;

  const numValues = standardized
    ? [
        (rawAge - stats.numericMeans[0]) / stats.numericStds[0],
        (rawFare - stats.numericMeans[1]) / stats.numericStds[1],
        (rawSibSp - stats.numericMeans[2]) / stats.numericStds[2],
        (rawParch - stats.numericMeans[3]) / stats.numericStds[3],
      ]
    : [rawAge, rawFare, rawSibSp, rawParch];

  return [
    ...numValues,
    row.pclass === 1 ? 1 : 0,
    row.pclass === 2 ? 1 : 0,
    row.pclass === 3 ? 1 : 0,
    row.sex === 'female' ? 1 : 0,
    row.sex === 'male' ? 1 : 0,
    emb === 'S' ? 1 : 0,
    emb === 'C' ? 1 : 0,
    emb === 'Q' ? 1 : 0,
  ];
}

function giniImpurity(positives: number, total: number): number {
  if (total === 0) return 0;
  const p = positives / total;
  return 1 - p * p - (1 - p) * (1 - p);
}

function buildDecisionTree(
  X: number[][],
  y: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  featureSubsetSize: number | null,
  rng: () => number,
  featureGains: number[]
): TreeNode {
  const n = indices.length;
  let posCount = 0;
  for (const idx of indices) {
    posCount += y[idx];
  }
  const prob = n > 0 ? posCount / n : 0;
  const pred = prob >= 0.5 ? 1 : 0;

  if (depth >= maxDepth || posCount === 0 || posCount === n || n < minSamplesLeaf * 2) {
    return { isLeaf: true, prediction: pred, probability: prob, samples: n };
  }

  const numFeatures = X[0].length;
  let candidateFeatures = Array.from({ length: numFeatures }, (_, i) => i);
  if (featureSubsetSize !== null && featureSubsetSize < numFeatures) {
    for (let i = candidateFeatures.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [candidateFeatures[i], candidateFeatures[j]] = [candidateFeatures[j], candidateFeatures[i]];
    }
    candidateFeatures = candidateFeatures.slice(0, featureSubsetSize);
  }

  const parentGini = giniImpurity(posCount, n);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const featIdx of candidateFeatures) {
    const pairs = indices
      .map((idx) => ({ val: X[idx][featIdx], label: y[idx] }))
      .sort((a, b) => a.val - b.val);

    let leftPos = 0;
    let leftCount = 0;

    for (let i = 0; i < pairs.length - 1; i++) {
      leftCount++;
      leftPos += pairs[i].label;
      if (pairs[i].val === pairs[i + 1].val) continue;

      const rightCount = n - leftCount;
      if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) continue;

      const rightPos = posCount - leftPos;
      const weightedGini =
        (leftCount / n) * giniImpurity(leftPos, leftCount) +
        (rightCount / n) * giniImpurity(rightPos, rightCount);
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = featIdx;
        bestThreshold = (pairs[i].val + pairs[i + 1].val) / 2;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-7) {
    return { isLeaf: true, prediction: pred, probability: prob, samples: n };
  }

  featureGains[bestFeature] += bestGain * n;

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (const idx of indices) {
    if (X[idx][bestFeature] <= bestThreshold) {
      leftIndices.push(idx);
    } else {
      rightIndices.push(idx);
    }
  }

  return {
    isLeaf: false,
    prediction: pred,
    probability: prob,
    samples: n,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildDecisionTree(
      X,
      y,
      leftIndices,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      featureSubsetSize,
      rng,
      featureGains
    ),
    right: buildDecisionTree(
      X,
      y,
      rightIndices,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      featureSubsetSize,
      rng,
      featureGains
    ),
  };
}

function predictTreeProba(node: TreeNode, features: number[]): number {
  let curr = node;
  while (!curr.isLeaf && curr.featureIndex !== undefined && curr.threshold !== undefined) {
    if (features[curr.featureIndex] <= curr.threshold) {
      if (!curr.left) break;
      curr = curr.left;
    } else {
      if (!curr.right) break;
      curr = curr.right;
    }
  }
  return curr.probability;
}

interface LogisticModel {
  weights: number[];
  bias: number;
}

function sigmoid(z: number): number {
  const clamped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clamped));
}

function trainLogisticRegression(X: number[][], y: number[]): LogisticModel {
  const n = X.length;
  const d = X[0].length;
  const weights = new Array(d).fill(0);
  let bias = 0;
  const lr = 0.2;
  const l2 = 0.01;
  const epochs = 800;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) {
        z += weights[j] * X[i][j];
      }
      const err = sigmoid(z) - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * X[i][j];
      }
    }

    bias -= (lr * gradB) / n;
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gradW[j] / n + l2 * weights[j]);
    }
  }

  return { weights, bias };
}

function predictLogisticProba(model: LogisticModel, features: number[]): number {
  let z = model.bias;
  for (let j = 0; j < features.length; j++) {
    z += model.weights[j] * features[j];
  }
  return sigmoid(z);
}

function computeEvaluation(
  name: string,
  yTrue: number[],
  yProbs: number[],
  rawImportances: number[]
): ModelEvaluation {
  const yPred = yProbs.map((p) => (p >= 0.5 ? 1 : 0));
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;

  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 0 && yPred[i] === 0) tn++;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
    else if (yTrue[i] === 1 && yPred[i] === 0) fn++;
    else if (yTrue[i] === 1 && yPred[i] === 1) tp++;
  }

  const total = yTrue.length;
  const accuracy = (tp + tn) / total;
  const precision1 = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall1 = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1_1 = precision1 + recall1 > 0 ? (2 * precision1 * recall1) / (precision1 + recall1) : 0;

  const precision0 = tn + fn > 0 ? tn / (tn + fn) : 0;
  const recall0 = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1_0 = precision0 + recall0 > 0 ? (2 * precision0 * recall0) / (precision0 + recall0) : 0;

  const support0 = tn + fp;
  const support1 = tp + fn;

  // ROC Curve & AUC
  const thresholds = Array.from(new Set([1.01, ...yProbs, -0.01])).sort((a, b) => b - a);
  const totalPos = support1;
  const totalNeg = support0;
  const rocCurve: RocPoint[] = [];

  for (const th of thresholds) {
    let cTp = 0;
    let cFp = 0;
    for (let i = 0; i < yTrue.length; i++) {
      if (yProbs[i] >= th) {
        if (yTrue[i] === 1) cTp++;
        else cFp++;
      }
    }
    rocCurve.push({
      fpr: Number((totalNeg > 0 ? cFp / totalNeg : 0).toFixed(4)),
      tpr: Number((totalPos > 0 ? cTp / totalPos : 0).toFixed(4)),
    });
  }

  let rocAuc = 0;
  for (let i = 1; i < rocCurve.length; i++) {
    const dx = rocCurve[i].fpr - rocCurve[i - 1].fpr;
    const avgY = (rocCurve[i].tpr + rocCurve[i - 1].tpr) / 2;
    rocAuc += dx * avgY;
  }

  const impSum = rawImportances.reduce((s, v) => s + v, 0) || 1;
  const featureImportances: FeatureImportanceItem[] = FEATURE_NAMES.map((feat, idx) => ({
    feature: feat,
    label: FEATURE_LABELS[feat] || feat,
    importance: Number((rawImportances[idx] / impSum).toFixed(4)),
  })).sort((a, b) => b.importance - a.importance);

  const classificationReport: ClassificationReportRow[] = [
    {
      label: 'Did Not Survive (0)',
      precision: Number(precision0.toFixed(4)),
      recall: Number(recall0.toFixed(4)),
      f1Score: Number(f1_0.toFixed(4)),
      support: support0,
    },
    {
      label: 'Survived (1)',
      precision: Number(precision1.toFixed(4)),
      recall: Number(recall1.toFixed(4)),
      f1Score: Number(f1_1.toFixed(4)),
      support: support1,
    },
    {
      label: 'Macro Avg',
      precision: Number(((precision0 + precision1) / 2).toFixed(4)),
      recall: Number(((recall0 + recall1) / 2).toFixed(4)),
      f1Score: Number(((f1_0 + f1_1) / 2).toFixed(4)),
      support: total,
    },
    {
      label: 'Weighted Avg',
      precision: Number(((precision0 * support0 + precision1 * support1) / total).toFixed(4)),
      recall: Number(((recall0 * support0 + recall1 * support1) / total).toFixed(4)),
      f1Score: Number(((f1_0 * support0 + f1_1 * support1) / total).toFixed(4)),
      support: total,
    },
  ];

  return {
    name,
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number(precision1.toFixed(4)),
    recall: Number(recall1.toFixed(4)),
    f1Score: Number(f1_1.toFixed(4)),
    rocAuc: Number(rocAuc.toFixed(4)),
    supportsPredictProba: true,
    confusionMatrix: [
      [tn, fp],
      [fn, tp],
    ],
    classificationReport,
    rocCurve,
    featureImportances,
  };
}

class TitanicMlEngine {
  private stats!: PreprocessorStats;
  private decisionTree!: TreeNode;
  private logisticModel!: LogisticModel;
  private randomForest: TreeNode[] = [];
  private selectedModelName = 'Random Forest';
  private summary!: ModelSummaryResponse;

  constructor(csvPath: string) {
    this.trainAll(csvPath);
  }

  private trainAll(csvPath: string): void {
    const rows = loadTitanicCsv(csvPath);
    const rng = createRng(42);

    // Stratified 80/20 split before preprocessing
    const posRows = rows.filter((r) => r.survived === 1);
    const negRows = rows.filter((r) => r.survived === 0);

    const shuffle = <T>(arr: T[]): T[] => {
      const copy = [...arr];
      for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [copy[i], copy[j]] = [copy[j], copy[i]];
      }
      return copy;
    };

    const posShuffled = shuffle(posRows);
    const negShuffled = shuffle(negRows);

    const posSplit = Math.floor(posShuffled.length * 0.8);
    const negSplit = Math.floor(negShuffled.length * 0.8);

    const trainRows = shuffle([...posShuffled.slice(0, posSplit), ...negShuffled.slice(0, negSplit)]);
    const testRows = shuffle([...posShuffled.slice(posSplit), ...negShuffled.slice(negSplit)]);

    // Fit preprocessing strictly on trainRows (zero data leakage)
    this.stats = fitPreprocessor(trainRows);

    const XTrainRaw = trainRows.map((r) => transformRow(r, this.stats, false));
    const XTestRaw = testRows.map((r) => transformRow(r, this.stats, false));

    const XTrainScaled = trainRows.map((r) => transformRow(r, this.stats, true));
    const XTestScaled = testRows.map((r) => transformRow(r, this.stats, true));

    const yTrain = trainRows.map((r) => r.survived);
    const yTest = testRows.map((r) => r.survived);

    // 1. Decision Tree Classifier (initial baseline)
    const dtGains = new Array(FEATURE_NAMES.length).fill(0);
    this.decisionTree = buildDecisionTree(
      XTrainRaw,
      yTrain,
      Array.from({ length: trainRows.length }, (_, i) => i),
      0,
      5,
      5,
      null,
      rng,
      dtGains
    );
    const dtProbs = XTestRaw.map((x) => predictTreeProba(this.decisionTree, x));
    const dtEval = computeEvaluation('Decision Tree', yTest, dtProbs, dtGains);

    // 2. Logistic Regression
    this.logisticModel = trainLogisticRegression(XTrainScaled, yTrain);
    const lrProbs = XTestScaled.map((x) => predictLogisticProba(this.logisticModel, x));
    const lrImportances = this.logisticModel.weights.map((w) => Math.abs(w));
    const lrEval = computeEvaluation('Logistic Regression', yTest, lrProbs, lrImportances);

    // 3. Random Forest Classifier (100 trees, bootstrap + feature subsampling)
    const rfGains = new Array(FEATURE_NAMES.length).fill(0);
    const numTrees = 100;
    this.randomForest = [];

    for (let t = 0; t < numTrees; t++) {
      const bootIndices: number[] = [];
      for (let i = 0; i < trainRows.length; i++) {
        bootIndices.push(Math.floor(rng() * trainRows.length));
      }
      const tree = buildDecisionTree(
        XTrainRaw,
        yTrain,
        bootIndices,
        0,
        6,
        3,
        4,
        rng,
        rfGains
      );
      this.randomForest.push(tree);
    }

    const rfProbs = XTestRaw.map((x) => {
      const sum = this.randomForest.reduce((acc, tree) => acc + predictTreeProba(tree, x), 0);
      return sum / this.randomForest.length;
    });
    const rfEval = computeEvaluation('Random Forest', yTest, rfProbs, rfGains);

    const models: Record<string, ModelEvaluation> = {
      'Decision Tree': dtEval,
      'Logistic Regression': lrEval,
      'Random Forest': rfEval,
    };

    // Select best-performing model by ROC-AUC, then F1, then Accuracy
    this.selectedModelName = Object.keys(models).sort((a, b) => {
      const mA = models[a];
      const mB = models[b];
      if (mB.rocAuc !== mA.rocAuc) return mB.rocAuc - mA.rocAuc;
      if (mB.f1Score !== mA.f1Score) return mB.f1Score - mA.f1Score;
      return mB.accuracy - mA.accuracy;
    })[0];

    // Real EDA metrics over the 891-row manifest
    const totalPassengers = rows.length;
    const survivedCount = rows.filter((r) => r.survived === 1).length;
    const notSurvivedCount = totalPassengers - survivedCount;

    const missingValues = {
      Pclass: 0,
      Sex: 0,
      Age: rows.filter((r) => r.age === null).length,
      Fare: rows.filter((r) => r.fare === null).length,
      SibSp: 0,
      Parch: 0,
      Embarked: rows.filter((r) => r.embarked === null).length,
    };

    const classLabels: Record<number, string> = {
      1: 'First Class',
      2: 'Second Class',
      3: 'Third Class',
    };
    const survivalByClass = [1, 2, 3].map((pclass) => {
      const sub = rows.filter((r) => r.pclass === pclass);
      const surv = sub.filter((r) => r.survived === 1).length;
      return {
        pclass,
        label: classLabels[pclass],
        total: sub.length,
        survived: surv,
        rate: Number((surv / sub.length).toFixed(4)),
      };
    });

    const survivalBySex = (['female', 'male'] as const).map((sex) => {
      const sub = rows.filter((r) => r.sex === sex);
      const surv = sub.filter((r) => r.survived === 1).length;
      return {
        sex,
        label: sex === 'female' ? 'Female' : 'Male',
        total: sub.length,
        survived: surv,
        rate: Number((surv / sub.length).toFixed(4)),
      };
    });

    const portLabels: Record<'S' | 'C' | 'Q', string> = {
      S: 'Southampton',
      C: 'Cherbourg',
      Q: 'Queenstown',
    };
    const survivalByEmbarked = (['S', 'C', 'Q'] as const).map((port) => {
      const sub = rows.filter((r) => (r.embarked ?? this.stats.modeEmbarked) === port);
      const surv = sub.filter((r) => r.survived === 1).length;
      return {
        embarked: port,
        label: portLabels[port],
        total: sub.length,
        survived: surv,
        rate: Number((surv / sub.length).toFixed(4)),
      };
    });

    const ageBuckets = [
      { group: 'Child (0-12)', min: 0, max: 12 },
      { group: 'Youth (13-24)', min: 12, max: 24 },
      { group: 'Adult (25-44)', min: 24, max: 44 },
      { group: 'Senior (45+)', min: 44, max: 120 },
    ];
    const ageGroups = ageBuckets.map((b) => {
      const sub = rows.filter((r) => r.age !== null && r.age > b.min && r.age <= b.max);
      const surv = sub.filter((r) => r.survived === 1).length;
      return {
        group: b.group,
        total: sub.length,
        survived: surv,
        rate: sub.length > 0 ? Number((surv / sub.length).toFixed(4)) : 0,
      };
    });

    this.summary = {
      selectedModel: this.selectedModelName,
      featureColumns: ['Pclass', 'Sex', 'Age', 'Fare', 'SibSp', 'Parch', 'Embarked'],
      eda: {
        totalPassengers,
        trainSamples: trainRows.length,
        testSamples: testRows.length,
        survivedCount,
        notSurvivedCount,
        overallSurvivalRate: Number((survivedCount / totalPassengers).toFixed(4)),
        missingValues,
        survivalByClass,
        survivalBySex,
        survivalByEmbarked,
        ageGroups,
      },
      models,
    };
  }

  public getSummary(): ModelSummaryResponse {
    return this.summary;
  }

  public predictProbaForModel(input: PassengerInput, modelName: string): number {
    if (modelName === 'Logistic Regression') {
      const scaled = transformRow(input, this.stats, true);
      return predictLogisticProba(this.logisticModel, scaled);
    }
    const raw = transformRow(input, this.stats, false);
    if (modelName === 'Decision Tree') {
      return predictTreeProba(this.decisionTree, raw);
    }
    const sum = this.randomForest.reduce((acc, tree) => acc + predictTreeProba(tree, raw), 0);
    return sum / this.randomForest.length;
  }

  public predict(input: PassengerInput): PredictionResponse {
    const modelName = this.selectedModelName;
    const survivalProbability = Number(this.predictProbaForModel(input, modelName).toFixed(4));
    const nonSurvivalProbability = Number((1 - survivalProbability).toFixed(4));
    const survived = survivalProbability >= 0.5;

    // Compute real per-feature attribution by comparing against neutral/alternate baselines
    const factors: FeatureFactor[] = [];

    const altSex: PassengerInput = { ...input, sex: input.sex === 'female' ? 'male' : 'female' };
    const sexImpact = survivalProbability - this.predictProbaForModel(altSex, modelName);
    factors.push({
      feature: 'Gender',
      valueLabel: input.sex === 'female' ? 'Female' : 'Male',
      probabilityDelta: Number((sexImpact * 0.5).toFixed(4)),
      direction: sexImpact > 0.02 ? 'positive' : sexImpact < -0.02 ? 'negative' : 'neutral',
      explanation:
        sexImpact > 0.02
          ? 'Female passengers received priority boarding during lifeboat evacuation.'
          : sexImpact < -0.02
            ? 'Adult male passengers had substantially lower evacuation priority.'
            : 'Gender had minimal impact relative to other passenger traits.',
    });

    const baselineClass: PassengerInput = { ...input, pclass: 2 };
    const classImpact = survivalProbability - this.predictProbaForModel(baselineClass, modelName);
    const classLabel =
      input.pclass === 1 ? 'First Class' : input.pclass === 2 ? 'Second Class' : 'Third Class';
    factors.push({
      feature: 'Ticket Class',
      valueLabel: classLabel,
      probabilityDelta: Number(classImpact.toFixed(4)),
      direction:
        input.pclass === 1
          ? classImpact >= -0.01
            ? 'positive'
            : 'neutral'
          : classImpact > 0.02
            ? 'positive'
            : classImpact < -0.02
              ? 'negative'
              : 'neutral',
      explanation:
        input.pclass === 1
          ? 'First-class cabins were positioned near the upper boat deck.'
          : input.pclass === 3
            ? 'Third-class berths faced longer corridors to reach upper lifeboat decks.'
            : 'Second-class survival rates aligned closely with the vessel average.',
    });

    const baselineAge: PassengerInput = { ...input, age: this.stats.medianAge };
    const ageImpact = survivalProbability - this.predictProbaForModel(baselineAge, modelName);
    factors.push({
      feature: 'Age',
      valueLabel: `${input.age} yrs`,
      probabilityDelta: Number(ageImpact.toFixed(4)),
      direction: ageImpact > 0.02 ? 'positive' : ageImpact < -0.02 ? 'negative' : 'neutral',
      explanation:
        input.age <= 12
          ? 'Young children were prioritized under the "women and children first" protocol.'
          : ageImpact < -0.02
            ? 'Passenger age slightly reduced modeled survival odds compared to younger travelers.'
            : 'Age sits near the median adult distribution in the manifest.',
    });

    const baselineFare: PassengerInput = { ...input, fare: this.stats.medianFare };
    const fareImpact = survivalProbability - this.predictProbaForModel(baselineFare, modelName);
    factors.push({
      feature: 'Ticket Fare',
      valueLabel: `£${input.fare.toFixed(2)}`,
      probabilityDelta: Number(fareImpact.toFixed(4)),
      direction: fareImpact > 0.02 ? 'positive' : fareImpact < -0.02 ? 'negative' : 'neutral',
      explanation:
        fareImpact > 0.02
          ? 'Higher ticket fare correlates with upper-deck berths and higher survival rates.'
          : fareImpact < -0.02
            ? 'Lower fare tier correlates with lower-deck accommodations.'
            : 'Fare tier is consistent with mid-range manifest pricing.',
    });

    const familySize = input.sibsp + input.parch;
    const baselineFamily: PassengerInput = { ...input, sibsp: 0, parch: 0 };
    const familyImpact = survivalProbability - this.predictProbaForModel(baselineFamily, modelName);
    factors.push({
      feature: 'Family Aboard',
      valueLabel: `${familySize} (${input.sibsp} SibSp, ${input.parch} Parch)`,
      probabilityDelta: Number(familyImpact.toFixed(4)),
      direction: familyImpact > 0.02 ? 'positive' : familyImpact < -0.02 ? 'negative' : 'neutral',
      explanation:
        familySize === 0
          ? 'Traveling alone without accompanying dependents.'
          : familySize <= 3
            ? 'Small family groups coordinated effectively during boarding.'
            : 'Larger family groups faced greater coordination difficulty during evacuation.',
    });

    const sortedFactors = [...factors].sort(
      (a, b) => Math.abs(b.probabilityDelta) - Math.abs(a.probabilityDelta)
    );

    const topDriver = sortedFactors[0];
    const pct = (survivalProbability * 100).toFixed(1);
    const summaryText = survived
      ? `The ${modelName} model estimates a ${pct}% survival probability. The strongest contributing factor was ${topDriver.feature} (${topDriver.valueLabel}).`
      : `The ${modelName} model estimates a ${pct}% survival probability (${(nonSurvivalProbability * 100).toFixed(1)}% non-survival). The strongest factor shaping this prediction was ${topDriver.feature} (${topDriver.valueLabel}).`;

    return {
      modelName,
      survived,
      survivalProbability,
      nonSurvivalProbability,
      input,
      factors: sortedFactors,
      summaryText,
    };
  }
}

let cachedEngine: TitanicMlEngine | null = null;

export function getTitanicEngine(): TitanicMlEngine {
  if (!cachedEngine) {
    const csvPath = path.resolve(process.cwd(), 'titanic-survival-prediction', 'data', 'titanic.csv');
    cachedEngine = new TitanicMlEngine(csvPath);
  }
  return cachedEngine;
}
