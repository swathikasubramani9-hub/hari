
export interface DataPoint {
  age: number;
  income: number;
  purchased: number; // 0 for No, 1 for Yes
}

export type MLAlgorithm = 'knn' | 'logistic';

export interface PredictionResult {
  prediction: 'Yes' | 'No';
  probability: number;
  algorithm: MLAlgorithm;
}

export interface ModelParams {
  k: number;
  learningRate: number;
  iterations: number;
}
