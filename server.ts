import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { getTitanicEngine, type PassengerInput } from './src/ml/titanicEngine.ts';

const PORT = Number(process.env.PORT) || 3000;

function validateInputBody(body: unknown): { valid: true; data: PassengerInput } | { valid: false; error: string } {
  if (!body || typeof body !== 'object') {
    return { valid: false, error: 'Invalid request payload.' };
  }
  const raw = body as Record<string, unknown>;

  const pclass = Number(raw.pclass);
  const sex = typeof raw.sex === 'string' ? raw.sex.toLowerCase().trim() : '';
  const age = Number(raw.age);
  const fare = Number(raw.fare);
  const sibsp = Number(raw.sibsp);
  const parch = Number(raw.parch);
  const embarked = typeof raw.embarked === 'string' ? raw.embarked.toUpperCase().trim() : '';

  if (![1, 2, 3].includes(pclass)) {
    return { valid: false, error: 'Passenger Class must be First (1), Second (2), or Third (3).' };
  }
  if (sex !== 'female' && sex !== 'male') {
    return { valid: false, error: 'Gender must be Female or Male.' };
  }
  if (!Number.isFinite(age) || age < 1 || age > 80) {
    return { valid: false, error: 'Age must be between 1 and 80 years.' };
  }
  if (!Number.isFinite(fare) || fare < 0 || fare > 1000) {
    return { valid: false, error: 'Ticket Fare must be a non-negative number (0 to 1000).' };
  }
  if (!Number.isInteger(sibsp) || sibsp < 0 || sibsp > 15) {
    return { valid: false, error: 'Siblings / Spouses aboard must be a non-negative whole number.' };
  }
  if (!Number.isInteger(parch) || parch < 0 || parch > 15) {
    return { valid: false, error: 'Parents / Children aboard must be a non-negative whole number.' };
  }
  if (embarked !== 'S' && embarked !== 'C' && embarked !== 'Q') {
    return { valid: false, error: 'Embarkation Port must be Southampton (S), Cherbourg (C), or Queenstown (Q).' };
  }

  return {
    valid: true,
    data: {
      pclass: pclass as 1 | 2 | 3,
      sex: sex as 'female' | 'male',
      age,
      fare,
      sibsp,
      parch,
      embarked: embarked as 'S' | 'C' | 'Q',
    },
  };
}

async function startServer() {
  const app = express();
  app.use(express.json());

  // Initialize and train the real ML engine at startup
  const engine = getTitanicEngine();

  app.get('/api/model/summary', (_req, res) => {
    try {
      res.json(engine.getSummary());
    } catch {
      res.status(500).json({ error: 'Unable to load trained model evaluation summary.' });
    }
  });

  app.post('/api/predict', (req, res) => {
    const validated = validateInputBody(req.body);
    if (!validated.valid) {
      res.status(400).json({ error: validated.error });
      return;
    }
    try {
      const result = engine.predict(validated.data);
      res.json(result);
    } catch {
      res.status(500).json({ error: 'Prediction failed. Please check passenger inputs and retry.' });
    }
  });

  app.get('/api/deliverables', (_req, res) => {
    try {
      const baseDir = path.resolve(process.cwd(), 'titanic-survival-prediction');
      const targetFiles = ['app.py', 'train_model.py', 'requirements.txt', 'README.md'];
      const files = targetFiles
        .filter((name) => fs.existsSync(path.join(baseDir, name)))
        .map((name) => ({
          name,
          content: fs.readFileSync(path.join(baseDir, name), 'utf-8'),
        }));
      res.json({ files });
    } catch {
      res.status(500).json({ error: 'Unable to read deliverable project files.' });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Titanic Survival Prediction server running on http://localhost:${PORT}`);
  });
}

startServer();
