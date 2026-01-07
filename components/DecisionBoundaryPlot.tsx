
import React, { useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { DataPoint, MLAlgorithm } from '../types';
import { KNN, LogisticRegression } from '../services/mlLogic';

interface Props {
  data: DataPoint[];
  algorithm: MLAlgorithm;
  currentAge: number;
  currentIncome: number;
  k: number;
}

const DecisionBoundaryPlot: React.FC<Props> = ({ data, algorithm, currentAge, currentIncome, k }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current) return;

    const margin = { top: 20, right: 20, bottom: 40, left: 60 };
    const width = 600 - margin.left - margin.right;
    const height = 400 - margin.top - margin.bottom;

    d3.select(svgRef.current).selectAll("*").remove();

    const svg = d3.select(svgRef.current)
      .attr("viewBox", `0 0 ${width + margin.left + margin.right} ${height + margin.top + margin.bottom}`)
      .append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    const xScale = d3.scaleLinear().domain([15, 85]).range([0, width]);
    const yScale = d3.scaleLinear().domain([15000, 155000]).range([height, 0]);

    // Draw Background Grid (Decision Boundary)
    const res = 40;
    const gridData = [];
    const model = algorithm === 'knn' 
      ? new KNN(data, k) 
      : new LogisticRegression(data, 0.1, 500);

    for (let x = 0; x <= res; x++) {
      for (let y = 0; y <= res; y++) {
        const ageVal = 15 + (x / res) * 70;
        const incVal = 15000 + (y / res) * 140000;
        const pred = model.predict(ageVal, incVal);
        gridData.push({
          x: xScale(ageVal),
          y: yScale(incVal),
          color: pred.prediction === 'Yes' ? 'rgba(34, 197, 94, 0.15)' : 'rgba(239, 68, 68, 0.15)'
        });
      }
    }

    svg.selectAll(".grid-cell")
      .data(gridData)
      .enter()
      .append("rect")
      .attr("x", d => d.x - (width/res)/2)
      .attr("y", d => d.y - (height/res)/2)
      .attr("width", width / res + 1)
      .attr("height", height / res + 1)
      .attr("fill", d => d.color);

    // X Axis
    svg.append("g")
      .attr("transform", `translate(0,${height})`)
      .call(d3.axisBottom(xScale).ticks(10))
      .attr("class", "text-slate-400");

    // Y Axis
    svg.append("g")
      .call(d3.axisLeft(yScale).ticks(8, "s"))
      .attr("class", "text-slate-400");

    // Labels
    svg.append("text")
      .attr("x", width / 2)
      .attr("y", height + 35)
      .attr("text-anchor", "middle")
      .attr("class", "text-xs font-medium fill-slate-500")
      .text("Age (Years)");

    svg.append("text")
      .attr("transform", "rotate(-90)")
      .attr("x", -height / 2)
      .attr("y", -50)
      .attr("text-anchor", "middle")
      .attr("class", "text-xs font-medium fill-slate-500")
      .text("Annual Income ($)");

    // Data points
    svg.selectAll(".point")
      .data(data)
      .enter()
      .append("circle")
      .attr("cx", d => xScale(d.age))
      .attr("cy", d => yScale(d.income))
      .attr("r", 3.5)
      .attr("fill", d => d.purchased === 1 ? "#22c55e" : "#ef4444")
      .attr("stroke", "white")
      .attr("stroke-width", 1)
      .attr("opacity", 0.8);

    // Current Test Point
    svg.append("circle")
      .attr("cx", xScale(currentAge))
      .attr("cy", yScale(currentIncome))
      .attr("r", 8)
      .attr("fill", "white")
      .attr("stroke", "#3b82f6")
      .attr("stroke-width", 3)
      .attr("class", "animate-pulse");

    svg.append("text")
      .attr("x", xScale(currentAge) + 12)
      .attr("y", yScale(currentIncome) + 4)
      .attr("class", "text-[10px] font-bold fill-blue-600")
      .text("TARGET");

  }, [data, algorithm, currentAge, currentIncome, k]);

  return (
    <div className="bg-white p-4 rounded-xl shadow-sm border border-slate-200">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-sm font-semibold text-slate-700 flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-blue-500"></span>
          Live Classification Map
        </h3>
        <div className="flex gap-4 text-[10px] uppercase tracking-wider font-bold">
          <span className="text-green-600 flex items-center gap-1">
            <span className="w-2 h-2 bg-green-500 rounded-full"></span> Purchased
          </span>
          <span className="text-red-600 flex items-center gap-1">
            <span className="w-2 h-2 bg-red-500 rounded-full"></span> Not Purchased
          </span>
        </div>
      </div>
      <svg ref={svgRef} className="w-full h-auto"></svg>
    </div>
  );
};

export default DecisionBoundaryPlot;
