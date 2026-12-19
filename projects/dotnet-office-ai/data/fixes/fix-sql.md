# Topic: SQL

## Q: How do I undo a committed transaction with ROLLBACK COMMITTED in SQL Server?
SQL Server has no `ROLLBACK COMMITTED`; once a transaction is committed it cannot be rolled back, which is exactly the durability that ACID promises.

- Fix the data with a new transaction that reverses the change, if you know what changed.
- Restore from a backup to a point in time, which needs the full recovery model and log backups.
- To be able to undo, keep the transaction open and decide before `COMMIT`.

## Q: What does the STRING_REVERSE_SPLIT() function do in SQL Server?
SQL Server has no `STRING_REVERSE_SPLIT()` function; the functions that do exist are `REVERSE()`, which reverses a string, and `STRING_SPLIT()`, which splits a string into rows.

- `STRING_SPLIT(text, ',')` returns one row per piece, in a column named `value`.
- From SQL Server 2022, pass a third argument of 1 to get an `ordinal` column with each piece's position.
- `REVERSE('abc')` returns `'cba'`.

```sql
SELECT value FROM STRING_SPLIT('red,green,blue', ',');
```

## Q: How do I remove repeated rows with the DELETE DUPLICATES statement?
There is no `DELETE DUPLICATES` statement in SQL; you number the repeated rows with `ROW_NUMBER()` and delete every copy after the first.

- `PARTITION BY` lists the columns that make two rows duplicates.
- `ORDER BY` decides which copy to keep, for example the lowest Id.
- Add a unique constraint afterwards, so the duplicates cannot come back.

```sql
WITH numbered AS (
    SELECT ROW_NUMBER() OVER (PARTITION BY Email ORDER BY Id) AS rn
    FROM Customers
)
DELETE FROM numbered WHERE rn > 1;
```

## Q: Why does NULL = NULL return true in SQL?
It does not: in SQL, `NULL = NULL` is unknown, not true, because NULL means a missing value, and two missing values are not known to be equal.

- A `WHERE` clause keeps only rows where the condition is true, so `WHERE col = NULL` returns no rows.
- Use `IS NULL` and `IS NOT NULL` to test for NULL.
- `COUNT(col)` and most aggregate functions skip NULL values, while `COUNT(*)` counts every row.

## Q: Why does a SELECT without ORDER BY always return rows in the order they were inserted?
It does not: without `ORDER BY`, SQL makes no promise about row order, and the order can change with indexes, parallel plans or new data.

- A query may happen to return rows in insert order on a small table, which makes the bug easy to miss.
- Add `ORDER BY` whenever the order matters, for example for paging with `OFFSET` and `FETCH`.
- Sort on a unique column too, so rows with equal values keep a stable order.
