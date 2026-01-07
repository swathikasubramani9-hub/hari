
import { DataPoint, PredictionResult } from '../types';

/**
 * Normalizes features to 0-1 range for better ML performance
 */
export const normalize = (val: number, min: number, max: number) => {
  if (max === min) return 0;
  return (val - min) / (max - min);
};

/**
 * K-Nearest Neighbors Implementation
 */
export class KNN {
  private data: DataPoint[] = [];
  private k: number = 3;

  constructor(data: DataPoint[], k: number = 3) {
    this.data = data;
    this.k = k;
  }

  predict(age: number, income: number): PredictionResult {
    // Basic normalization ranges
    const minAge = 18, maxAge = 80;
    const minInc = 20000, maxInc = 150000;

    const normAge = normalize(age, minAge, maxAge);
    const normInc = normalize(income, minInc, maxInc);

    const distances = this.data.map(point => {
      const dAge = normalize(point.age, minAge, maxAge) - normAge;
      const dInc = normalize(point.income, minInc, maxInc) - normInc;
      return {
        dist: Math.sqrt(dAge * dAge + dInc * dInc),
        purchased: point.purchased
      };
    });

    distances.sort((a, b) => a.dist - b.dist);
    const neighbors = distances.slice(0, this.k);
    const yesCount = neighbors.filter(n => n.purchased === 1).length;
    const probability = yesCount / this.k;

    return {
      prediction: probability >= 0.5 ? 'Yes' : 'No',
      probability,
      algorithm: 'knn'
    };
  }
}

/**
 * Simple Logistic Regression Implementation
 */
export class LogisticRegression {
  private weights: number[] = [0, 0]; // age, income
  private bias: number = 0;

  constructor(data: DataPoint[], lr: number = 0.1, iterations: number = 1000) {
    this.train(data, lr, iterations);
  }

  private sigmoid(z: number): number {
    return 1 / (1 + Math.exp(-z));
  }

  private train(data: DataPoint[], lr: number, iterations: number) {
    // Basic scaling for data
    const scaledData = data.map(d => ({
      x1: normalize(d.age, 18, 80),
      x2: normalize(d.income, 20000, 150000),
      y: d.purchased
    }));

    for (let i = 0; i < iterations; i++) {
      let dw1 = 0, dw2 = 0, db = 0;
      
      for (const d of scaledData) {
        const z = this.weights[0] * d.x1 + this.weights[1] * d.x2 + this.bias;
        const h = this.sigmoid(z);
        const error = h - d.y;
        
        dw1 += error * d.x1;
        dw2 += error * d.x2;
        db += error;
      }

      this.weights[0] -= (lr * dw1) / scaledData.length;
      this.weights[1] -= (lr * dw2) / scaledData.length;
      this.bias -= (lr * db) / scaledData.length;
    }
  }

  predict(age: number, income: number): PredictionResult {
    const x1 = normalize(age, 18, 80);
    const x2 = normalize(income, 20000, 150000);
    const z = this.weights[0] * x1 + this.weights[1] * x2 + this.bias;
    const probability = this.sigmoid(z);

    return {
      prediction: probability >= 0.5 ? 'Yes' : 'No',
      probability,
      algorithm: 'logistic'
    };
  }
}

export const generateSyntheticData = (count: number = 100): DataPoint[] => {
  const data: DataPoint[] = [];
  for (let i = 0; i < count; i++) {
    const age = Math.floor(Math.random() * 62) + 18;
    const income = Math.floor(Math.random() * 130000) + 20000;
    
    // Purchase logic: Older people with high income likely to buy
    // Boundary: (Age/80 * 0.5 + Income/150000 * 0.5) > 0.6 + noise
    const score = (age / 80) * 0.4 + (income / 150000) * 0.6;
    const purchased = score + (Math.random() * 0.4 - 0.2) > 0.55 ? 1 : 0;
    
    data.push({ age, income, purchased });
  }
  return data;
};
