# SQL Foundations

## Joins

An inner join keeps only rows that match in both tables. A left join keeps every row of the left table and fills the right side with NULL when there is no match.

## Grouping

GROUP BY collapses rows that share a value. WHERE filters rows before grouping and HAVING filters the groups afterwards.

## Window functions

A window function calculates over related rows without collapsing them. ROW_NUMBER, RANK and running totals with OVER are the common cases.

## Indexes

An index lets the database find rows without reading the whole table. It speeds up reads and slows down inserts and updates.
