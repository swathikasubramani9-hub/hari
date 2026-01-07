
import React, { useState, useEffect, useMemo } from 'react';
import { generateSyntheticData, KNN, LogisticRegression } from './services/mlLogic';
import { getAIInsights } from './services/geminiService';
import { DataPoint, MLAlgorithm, PredictionResult } from './types';
import DecisionBoundaryPlot from './components/DecisionBoundaryPlot';

const App: React.FC = () => {
  const [data, setData] = useState<DataPoint[]>([]);
  const [age, setAge] = useState<number>(35);
  const [income, setIncome] = useState<number>(75000);
  const [activeAlgorithm, setActiveAlgorithm] = useState<MLAlgorithm>('knn');
  const [k, setK] = useState<number>(5);
  const [aiInsight, setAiInsight] = useState<string | null>(null);
  const [isLoadingInsight, setIsLoadingInsight] = useState(false);

  // Initialize data
  useEffect(() => {
    setData(generateSyntheticData(150));
  }, []);

  const knnModel = useMemo(() => new KNN(data, k), [data, k]);
  const logRegModel = useMemo(() => new LogisticRegression(data, 0.1, 1000), [data]);

  const knnResult = knnModel.predict(age, income);
  const logRegResult = logRegModel.predict(age, income);

  const currentResult = activeAlgorithm === 'knn' ? knnResult : logRegResult;

  const handleFetchInsights = async () => {
    setIsLoadingInsight(true);
    const insight = await getAIInsights(
      age, 
      income, 
      `${knnResult.prediction} (${(knnResult.probability * 100).toFixed(1)}%)`,
      `${logRegResult.prediction} (${(logRegResult.probability * 100).toFixed(1)}%)`
    );
    setAiInsight(insight);
    setIsLoadingInsight(false);
  };

  const resetData = () => {
    setData(generateSyntheticData(150));
    setAiInsight(null);
  };

  return (
    <div className="min-h-screen bg-slate-50 pb-20">
      {/* Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center">
              <svg className="w-5 h-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 7h8m0 0v8m0-8l-8 8-4-4-6 6" />
              </svg>
            </div>
            <h1 className="text-xl font-bold tracking-tight text-slate-800">PurchasePredictor Pro</h1>
          </div>
          <button 
            onClick={resetData}
            className="text-sm font-medium text-slate-500 hover:text-indigo-600 transition-colors flex items-center gap-1"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
            </svg>
            Regenerate Dataset
          </button>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 mt-8 grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Sidebar Controls */}
        <div className="lg:col-span-4 space-y-6">
          <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200">
            <h2 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-6">User Parameters</h2>
            
            <div className="space-y-6">
              <div>
                <div className="flex justify-between mb-2">
                  <label className="text-sm font-semibold text-slate-700">Age</label>
                  <span className="text-sm font-mono bg-slate-100 px-2 py-0.5 rounded text-indigo-600 font-bold">{age}</span>
                </div>
                <input 
                  type="range" min="18" max="80" step="1"
                  value={age} onChange={(e) => setAge(parseInt(e.target.value))}
                  className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                />
                <div className="flex justify-between mt-1 text-[10px] text-slate-400 font-medium">
                  <span>18yr</span>
                  <span>80yr</span>
                </div>
              </div>

              <div>
                <div className="flex justify-between mb-2">
                  <label className="text-sm font-semibold text-slate-700">Annual Income</label>
                  <span className="text-sm font-mono bg-slate-100 px-2 py-0.5 rounded text-indigo-600 font-bold">${income.toLocaleString()}</span>
                </div>
                <input 
                  type="range" min="20000" max="150000" step="1000"
                  value={income} onChange={(e) => setIncome(parseInt(e.target.value))}
                  className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                />
                <div className="flex justify-between mt-1 text-[10px] text-slate-400 font-medium">
                  <span>$20k</span>
                  <span>$150k</span>
                </div>
              </div>
            </div>
          </div>

          <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-200">
            <h2 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-6">Algorithm Config</h2>
            
            <div className="flex p-1 bg-slate-100 rounded-xl mb-6">
              <button 
                onClick={() => setActiveAlgorithm('knn')}
                className={`flex-1 py-2 text-xs font-bold rounded-lg transition-all ${activeAlgorithm === 'knn' ? 'bg-white text-indigo-600 shadow-sm' : 'text-slate-500 hover:text-slate-700'}`}
              >
                K-Nearest Neighbors
              </button>
              <button 
                onClick={() => setActiveAlgorithm('logistic')}
                className={`flex-1 py-2 text-xs font-bold rounded-lg transition-all ${activeAlgorithm === 'logistic' ? 'bg-white text-indigo-600 shadow-sm' : 'text-slate-500 hover:text-slate-700'}`}
              >
                Logistic Regression
              </button>
            </div>

            {activeAlgorithm === 'knn' && (
              <div>
                <div className="flex justify-between mb-2">
                  <label className="text-sm font-semibold text-slate-700">K Neighbors</label>
                  <span className="text-sm font-mono bg-slate-100 px-2 py-0.5 rounded text-indigo-600 font-bold">{k}</span>
                </div>
                <input 
                  type="range" min="1" max="21" step="2"
                  value={k} onChange={(e) => setK(parseInt(e.target.value))}
                  className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                />
              </div>
            )}

            {activeAlgorithm === 'logistic' && (
              <div className="text-xs text-slate-500 italic bg-blue-50 p-3 rounded-lg border border-blue-100">
                Logistic Regression creates a linear boundary based on trained weights. It's more computationally efficient for large datasets but assumes a linear relationship.
              </div>
            )}
          </div>
        </div>

        {/* Visualizer & Results */}
        <div className="lg:col-span-8 space-y-6">
          
          {/* Main Visualizer */}
          <DecisionBoundaryPlot 
            data={data} 
            algorithm={activeAlgorithm} 
            currentAge={age} 
            currentIncome={income}
            k={k}
          />

          {/* Results Comparison */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className={`p-6 rounded-2xl border transition-all ${activeAlgorithm === 'knn' ? 'bg-indigo-50 border-indigo-200 ring-2 ring-indigo-500 ring-opacity-20' : 'bg-white border-slate-200'}`}>
              <div className="flex justify-between items-start mb-4">
                <h3 className="text-sm font-bold text-slate-800 uppercase tracking-tight">K-NN Prediction</h3>
                <span className={`px-2 py-1 rounded text-[10px] font-bold uppercase ${knnResult.prediction === 'Yes' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'}`}>
                  {knnResult.prediction}
                </span>
              </div>
              <div className="text-3xl font-bold text-slate-900 mb-1">
                {(knnResult.probability * 100).toFixed(0)}% <span className="text-sm font-normal text-slate-500">Likelihood</span>
              </div>
              <div className="w-full bg-slate-200 h-1.5 rounded-full overflow-hidden">
                <div 
                  className={`h-full transition-all duration-500 ${knnResult.prediction === 'Yes' ? 'bg-green-500' : 'bg-red-500'}`} 
                  style={{ width: `${knnResult.probability * 100}%` }}
                ></div>
              </div>
            </div>

            <div className={`p-6 rounded-2xl border transition-all ${activeAlgorithm === 'logistic' ? 'bg-indigo-50 border-indigo-200 ring-2 ring-indigo-500 ring-opacity-20' : 'bg-white border-slate-200'}`}>
              <div className="flex justify-between items-start mb-4">
                <h3 className="text-sm font-bold text-slate-800 uppercase tracking-tight">Logistic Regression</h3>
                <span className={`px-2 py-1 rounded text-[10px] font-bold uppercase ${logRegResult.prediction === 'Yes' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'}`}>
                  {logRegResult.prediction}
                </span>
              </div>
              <div className="text-3xl font-bold text-slate-900 mb-1">
                {(logRegResult.probability * 100).toFixed(0)}% <span className="text-sm font-normal text-slate-500">Likelihood</span>
              </div>
              <div className="w-full bg-slate-200 h-1.5 rounded-full overflow-hidden">
                <div 
                  className={`h-full transition-all duration-500 ${logRegResult.prediction === 'Yes' ? 'bg-green-500' : 'bg-red-500'}`} 
                  style={{ width: `${logRegResult.probability * 100}%` }}
                ></div>
              </div>
            </div>
          </div>

          {/* AI Insights Section */}
          <div className="bg-gradient-to-br from-slate-900 to-indigo-950 p-8 rounded-3xl text-white shadow-xl relative overflow-hidden group">
            <div className="absolute top-0 right-0 w-64 h-64 bg-indigo-500 rounded-full blur-[100px] opacity-20 group-hover:opacity-30 transition-opacity"></div>
            
            <div className="relative z-10">
              <div className="flex items-center gap-3 mb-6">
                <div className="p-2 bg-white/10 rounded-lg backdrop-blur-md">
                  <svg className="w-5 h-5 text-indigo-400" fill="currentColor" viewBox="0 0 24 24">
                    <path d="M12 2L4.5 20.29l.71.71L12 18l6.79 3 .71-.71L12 2z" />
                  </svg>
                </div>
                <div>
                  <h3 className="font-bold text-lg">AI behavioral Analyst</h3>
                  <p className="text-indigo-300 text-xs">Powered by Gemini 3</p>
                </div>
              </div>

              {aiInsight ? (
                <div className="prose prose-invert max-w-none text-slate-300 text-sm leading-relaxed animate-in fade-in slide-in-from-bottom-2 duration-700">
                  {aiInsight.split('\n').map((line, i) => (
                    <p key={i} className="mb-2">{line}</p>
                  ))}
                  <button 
                    onClick={handleFetchInsights}
                    disabled={isLoadingInsight}
                    className="mt-4 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 rounded-xl text-xs font-bold transition-all flex items-center gap-2"
                  >
                    {isLoadingInsight ? 'Analyzing...' : 'Refresh AI Analysis'}
                  </button>
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center py-6 text-center">
                  <p className="text-slate-400 text-sm mb-6 max-w-sm">
                    Get a personalized AI breakdown explaining the behavioral patterns behind these predictions.
                  </p>
                  <button 
                    onClick={handleFetchInsights}
                    disabled={isLoadingInsight}
                    className="px-8 py-3 bg-white text-indigo-950 rounded-2xl font-bold hover:scale-105 transition-all shadow-lg flex items-center gap-2"
                  >
                    {isLoadingInsight ? (
                      <>
                        <svg className="animate-spin h-4 w-4 text-indigo-900" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                        </svg>
                        Synthesizing Insights...
                      </>
                    ) : (
                      'Generate Behavioral Insight'
                    )}
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>
      </main>

      {/* Floating Status Bar for Mobile Accessibility */}
      <div className="fixed bottom-6 left-1/2 -translate-x-1/2 bg-white/80 backdrop-blur-xl border border-white/40 shadow-2xl px-6 py-3 rounded-full flex items-center gap-4 z-40 transition-all hover:scale-105">
        <div className="flex flex-col">
          <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">Current Decision</span>
          <span className={`text-sm font-black ${currentResult.prediction === 'Yes' ? 'text-green-600' : 'text-red-600'}`}>
            {currentResult.prediction} ({Math.round(currentResult.probability * 100)}%)
          </span>
        </div>
        <div className="h-8 w-px bg-slate-200"></div>
        <div className="flex flex-col">
          <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">Algorithm</span>
          <span className="text-sm font-black text-slate-800">
            {activeAlgorithm === 'knn' ? 'K-NN (v3.2)' : 'LOGREG (v1.0)'}
          </span>
        </div>
      </div>
    </div>
  );
};

export default App;
