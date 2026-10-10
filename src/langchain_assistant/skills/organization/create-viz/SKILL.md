---
name: create-viz
description: "Turn a query result or dataset into a chart that answers the question being asked. Picks the chart type from the question (line for trends, sorted bar for comparisons, scatter for relationships), then writes runnable matplotlib code or a Vega-Lite spec with a title, axis labels and units, plus one sentence on what the chart shows."
---

# create-viz

1. Find the data to plot: the latest query result in this conversation, or data the user provides.
2. Pick the chart type from the question:
   - change over time: line chart
   - comparing categories: bar chart, sorted by value
   - share of a whole (5 parts or fewer): stacked bar
   - relationship between two numbers: scatter plot
3. Write a complete, runnable Python snippet (matplotlib) or a Vega-Lite JSON spec that draws it, with a title, axis labels and units.
4. Below the chart code, state in one sentence what the chart shows.
