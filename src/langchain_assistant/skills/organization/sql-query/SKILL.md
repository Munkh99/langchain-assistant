---
name: sql-query
description: "Turn a business question into one SQL query against the data warehouse, run it, and return the result as a table with a short read-out. Use for metrics, rankings, counts and trends, such as top customers by ARPU or monthly churn by region. It confirms tables and columns first and never guesses at a schema."
---

# sql-query

1. Restate the question as the metric, filters, grouping and time range it needs.
2. Confirm the tables and columns before writing the query. If no warehouse tool is available, ask the user for the table schema.
3. Write one query. Use CTEs for multi-step logic and always add a `LIMIT` while exploring.
4. If a query tool is available, run it. If not, give the query in a `sql` code block and say it has not been run.
5. Return the result as a markdown table, then one or two sentences on what it shows.
