# SQL Indexing & B-Trees
Database indexes accelerate SELECT lookups by maintaining sorted search structures.
B+ Trees store all row pointers in leaf nodes linked sequentially for fast range scans.
Hash indexes provide O(1) equality lookups but do not support range queries.
Composite indexes follow the leftmost prefix rule during query planning.
Over-indexing slows down INSERT and UPDATE operations due to index maintenance.
