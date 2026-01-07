
import { GoogleGenAI } from "@google/genai";

export const getAIInsights = async (
  age: number, 
  income: number, 
  knnResult: string, 
  logRegResult: string
) => {
  try {
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    const prompt = `
      User Profile:
      - Age: ${age}
      - Income: $${income.toLocaleString()}
      
      Predictions:
      - KNN: ${knnResult}
      - Logistic Regression: ${logRegResult}
      
      Task:
      Provide a brief, professional human-like explanation of why the models might have predicted this. 
      Mention how Age and Income generally correlate with purchasing behavior for a "Product" (like a car or luxury item).
      Keep it under 100 words. Format with simple markdown.
    `;

    const response = await ai.models.generateContent({
      model: 'gemini-3-flash-preview',
      contents: prompt,
    });

    return response.text;
  } catch (error) {
    console.error("Gemini Error:", error);
    return "I couldn't generate insights at this moment. Please check your network or try again.";
  }
};
