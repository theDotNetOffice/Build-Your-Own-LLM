# Topic: SQL

## Q: In what order does SQL Server logically process the clauses of a SELECT statement?
The logical order is FROM and JOIN, then WHERE, GROUP BY, HAVING, SELECT, DISTINCT, ORDER BY, and finally TOP or OFFSET/FETCH.

- This is the order the query is evaluated in meaning, not the order you type it.
- It explains why a column alias made in SELECT cannot be used in WHERE, because WHERE runs earlier.
- ORDER BY runs after SELECT, so it can use the alias.
- The optimizer may physically run steps in another order, but the result must match this logical order.

## Q: Why does this query fail: SELECT Price * Qty AS LineTotal FROM OrderLines WHERE LineTotal > 100?
The alias LineTotal does not exist yet when WHERE runs, because WHERE is evaluated before SELECT.

Repeat the expression, or compute it once in a CTE or CROSS APPLY and filter outside:

```sql
SELECT ol.OrderId, x.LineTotal
FROM OrderLines AS ol
CROSS APPLY (SELECT ol.Price * ol.Qty AS LineTotal) AS x
WHERE x.LineTotal > 100;
```

CROSS APPLY runs the small inner SELECT once per row, so the new column is available to WHERE. Repeating `Price * Qty` in WHERE also works and performs the same.

## Q: How do I sort query results by more than one column, in different directions?
List the columns in ORDER BY, separated by commas, each with its own ASC or DESC.

- The second column only breaks ties in the first, the third breaks ties in the second, and so on.
- ASC is the default, so you only need to write DESC where you want it.

```sql
SELECT Name, Department, Salary
FROM Employees
ORDER BY Department ASC, Salary DESC, Name;
```

This groups employees by department, shows the highest paid first inside each department, and sorts equal salaries by name. Without ORDER BY, SQL Server never promises any row order, even if results look sorted.

## Q: Where do NULL values appear when I sort in SQL Server?
SQL Server treats NULL as the lowest value, so NULLs come first in ascending order and last in descending order.

SQL Server has no NULLS FIRST or NULLS LAST option, so use a CASE expression as the first sort key when you need control:

```sql
SELECT Name, ShippedDate
FROM Orders
ORDER BY CASE WHEN ShippedDate IS NULL THEN 1 ELSE 0 END,
         ShippedDate;
```

Here shipped orders appear first in date order, and unshipped orders (NULL dates) go to the end. Other databases, such as PostgreSQL, sort NULLs differently by default, so do not assume the same behaviour everywhere.

## Q: What is the difference between TOP and OFFSET/FETCH in SQL Server?
TOP returns the first N rows, while OFFSET/FETCH skips a number of rows and then returns the next N, which makes it the standard way to page.

- TOP is SQL Server specific; OFFSET/FETCH is ANSI standard syntax.
- OFFSET/FETCH requires an ORDER BY clause; TOP works without one, but then the rows you get are not predictable.
- TOP supports `WITH TIES` and `PERCENT`; OFFSET/FETCH does not.
- TOP can also be used with UPDATE and DELETE to limit how many rows change.

For "give me the 10 newest orders", TOP with ORDER BY is fine. For page 5 of a grid, use OFFSET/FETCH or keyset paging.

## Q: Write a query that returns page 3 of a Products table, 20 rows per page, ordered by name.
Skip (page - 1) * page size rows with OFFSET, then take the page size with FETCH NEXT.

```sql
DECLARE @PageNumber int = 3, @PageSize int = 20;

SELECT ProductId, Name, Price
FROM Products
ORDER BY Name, ProductId
OFFSET (@PageNumber - 1) * @PageSize ROWS
FETCH NEXT @PageSize ROWS ONLY;
```

ProductId is added to ORDER BY as a tie-breaker. If two products share a name and the order is not unique, a row can appear on two pages or on none. Always make the paging order unique.

## Q: Why does OFFSET paging get slow on deep pages, and what is keyset pagination?
OFFSET still reads and throws away every skipped row, so page 5,000 costs far more than page 1. Keyset pagination instead remembers the last key seen and seeks straight past it.

```sql
SELECT TOP (20) OrderId, OrderDate, Total
FROM Orders
WHERE OrderId > @LastOrderId
ORDER BY OrderId;
```

- With an index on the sort key, each page is a quick index seek, no matter how deep.
- The client sends back the last OrderId from the previous page.
- The trade-off: you cannot jump directly to page 300, only go next or previous. It suits infinite scroll and APIs well.

## Q: What does TOP WITH TIES do in SQL Server?
`TOP (n) WITH TIES` returns the first n rows plus any extra rows that tie with the last row on the ORDER BY columns.

- It requires an ORDER BY clause.
- It is useful when cutting at exactly n rows would be unfair or misleading.

```sql
SELECT TOP (3) WITH TIES Name, Score
FROM Players
ORDER BY Score DESC;
```

If the scores are 98, 95, 90, 90 and 85, this returns four players, because two share third place. Plain `TOP (3)` would pick one of the two 90s at random.

## Q: What does GROUP BY do in a SQL query?
GROUP BY collapses rows that share the same values in the listed columns into one row per group, so aggregate functions like SUM and COUNT can run per group.

```sql
SELECT CustomerId, COUNT(*) AS OrderCount, SUM(Total) AS TotalSpent
FROM Orders
GROUP BY CustomerId;
```

- Every column in SELECT must either be in GROUP BY or be inside an aggregate.
- NULL values in a grouping column form their own single group.
- The output is not sorted by the groups unless you add ORDER BY.

## Q: What is the difference between COUNT(*), COUNT(column) and COUNT(DISTINCT column)?
COUNT(*) counts all rows, COUNT(column) counts rows where that column is not NULL, and COUNT(DISTINCT column) counts the different non-NULL values.

For an Orders table with 5 rows where CouponCode holds 'A', 'A', 'B', NULL, NULL:

- `COUNT(*)` returns 5.
- `COUNT(CouponCode)` returns 3.
- `COUNT(DISTINCT CouponCode)` returns 2.

Use COUNT(*) to count rows; it is not slower than COUNT(1). Use COUNT(column) only when you really mean "rows where this value is filled in", because the NULL rule surprises many developers.

## Q: Why does SELECT CustomerId, OrderDate, SUM(Total) FROM Orders GROUP BY CustomerId fail?
OrderDate is neither grouped nor aggregated, so SQL Server cannot know which of the customer's many dates to show and raises an error.

Fix it by deciding what you actually want:

```sql
-- one row per customer, with their latest order date
SELECT CustomerId, MAX(OrderDate) AS LastOrder, SUM(Total) AS TotalSpent
FROM Orders
GROUP BY CustomerId;
```

Or, if you want one row per customer per day, add OrderDate to GROUP BY. Some other databases allow this mistake and silently pick any value, which hides bugs, so SQL Server's error is helpful here.

## Q: Write a query that lists each department's employee count and average salary, only for departments with more than 5 employees.
Group by department, aggregate, and filter the groups with HAVING.

Sample table Employees(EmployeeId, Name, DepartmentId, Salary):

```sql
SELECT DepartmentId,
       COUNT(*)    AS EmployeeCount,
       AVG(Salary) AS AvgSalary
FROM Employees
GROUP BY DepartmentId
HAVING COUNT(*) > 5
ORDER BY AvgSalary DESC;
```

- HAVING filters after grouping, so it can use COUNT(*).
- If Salary is an INT column, AVG returns an integer and drops the fraction. Use `AVG(CAST(Salary AS decimal(12,2)))` when you need decimals.

## Q: What does DISTINCT do, and when is it a warning sign?
DISTINCT removes duplicate rows from the result, comparing all selected columns together.

- It applies to the whole row, not just the first column.
- It treats NULLs as equal, so several NULLs become one.

It becomes a warning sign when it is added to hide duplicates caused by a wrong join. For example, joining Customers to Orders and then using DISTINCT to get each customer once makes the server build and sort every combination first. Using `WHERE EXISTS (SELECT 1 FROM Orders ...)` states the real intent and is usually cheaper. If you need DISTINCT to make a query "look right", check the joins first.

## Q: How do aggregate functions like SUM and AVG treat NULL values?
All aggregate functions except COUNT(*) ignore NULL values completely.

- `SUM` adds only the non-NULL values; if every value is NULL, it returns NULL, not 0.
- `AVG` divides by the number of non-NULL values, so NULLs do not pull the average down.
- `MIN` and `MAX` skip NULLs.

This can change results. If Rating holds 4, 2 and NULL, `AVG(Rating)` is 3, not 2. If a missing rating should count as zero, write `AVG(COALESCE(Rating, 0))`. Wrap SUM in `COALESCE(SUM(x), 0)` when a report must show 0 instead of NULL.

## Q: Why does WHERE MiddleName = NULL return no rows even when some MiddleName values are NULL?
NULL means "unknown", so comparing anything to NULL with = gives UNKNOWN, not TRUE, and WHERE keeps only TRUE rows.

Use the IS NULL operator instead:

```sql
SELECT FirstName, LastName
FROM People
WHERE MiddleName IS NULL;
```

- SQL uses three-valued logic: TRUE, FALSE and UNKNOWN.
- `NULL = NULL` and `NULL <> 'A'` are both UNKNOWN.
- For "not equal, including NULLs", write `WHERE MiddleName <> 'Lee' OR MiddleName IS NULL`.

## Q: What is the difference between COALESCE and ISNULL in SQL Server?
Both return a replacement when a value is NULL, but ISNULL is SQL Server specific and takes two arguments, while COALESCE is ANSI standard and takes any number.

- COALESCE returns the first non-NULL argument: `COALESCE(Mobile, HomePhone, 'none')`.
- ISNULL's result type comes from its first argument, so a longer replacement can be silently truncated. COALESCE picks the type with the highest precedence among its arguments.
- COALESCE is expanded into a CASE expression, so a subquery inside it may run twice.
- The nullability of the result differs, which matters for computed columns.

Prefer COALESCE for portable code and multiple fallbacks.

## Q: Why does NOT IN return no rows when the subquery contains a NULL?
`x NOT IN (1, 2, NULL)` means `x <> 1 AND x <> 2 AND x <> NULL`, and the last comparison is UNKNOWN, so no row can ever pass.

```sql
-- returns nothing if any Orders.CustomerId is NULL
SELECT Name FROM Customers
WHERE CustomerId NOT IN (SELECT CustomerId FROM Orders);

-- safe version
SELECT c.Name FROM Customers AS c
WHERE NOT EXISTS (SELECT 1 FROM Orders AS o
                  WHERE o.CustomerId = c.CustomerId);
```

NOT EXISTS is not affected by NULLs. Prefer it over NOT IN with subqueries, or add `WHERE CustomerId IS NOT NULL` inside the subquery.

## Q: What does NULLIF do, and when is it useful?
`NULLIF(a, b)` returns NULL when a equals b, and otherwise returns a.

Its most common use is avoiding divide-by-zero errors:

```sql
SELECT ProductId,
       Revenue / NULLIF(UnitsSold, 0) AS AvgPrice
FROM Sales;
```

When UnitsSold is 0, the divisor becomes NULL, so the result is NULL instead of an error that stops the whole query. You can combine it with COALESCE to show a default, such as `COALESCE(Revenue / NULLIF(UnitsSold, 0), 0)`. It is also handy for turning empty strings into NULL: `NULLIF(TRIM(Email), '')`.

## Q: What does a RIGHT JOIN do, and why do developers rarely use it?
A RIGHT JOIN keeps every row from the right-hand table and fills the left-hand columns with NULL where no match exists.

- `A RIGHT JOIN B` gives exactly the same rows as `B LEFT JOIN A`.
- Most teams write everything as LEFT JOIN because reading left to right, "keep everything from the first table", is easier to follow.
- Mixing LEFT and RIGHT joins in one query makes it hard to see which table is preserved.

There is no performance difference. Rewriting a RIGHT JOIN as a LEFT JOIN by swapping the table order is purely for readability.

## Q: What does a FULL OUTER JOIN return?
A FULL OUTER JOIN returns all matched rows plus the unmatched rows from both sides, with NULLs filling the missing side.

It is useful for comparing two lists, such as products in the warehouse system versus products in the web shop:

```sql
SELECT COALESCE(w.Sku, s.Sku) AS Sku,
       CASE WHEN w.Sku IS NULL THEN 'Shop only'
            WHEN s.Sku IS NULL THEN 'Warehouse only'
            ELSE 'Both' END AS Status
FROM WarehouseItems AS w
FULL OUTER JOIN ShopItems AS s ON s.Sku = w.Sku;
```

Rows found in only one system are exactly the ones that need attention.

## Q: What is a CROSS JOIN, and when is it actually useful?
A CROSS JOIN returns every combination of rows from two tables, called a Cartesian product, so 10 rows times 5 rows gives 50 rows.

It has no ON clause. Useful cases:

- Generating all combinations, such as every size with every colour for a product catalogue.
- Building a report grid, such as every store for every day, then LEFT JOIN actual sales so days with no sales show 0.

```sql
SELECT s.SizeName, c.ColorName
FROM Sizes AS s
CROSS JOIN Colors AS c;
```

Be careful: an accidental cross join between two large tables can produce millions of rows and hurt the server.

## Q: Write a self join that lists each employee with their manager's name.
Join the Employees table to itself with two aliases, one for the employee and one for the manager.

Sample table Employees(EmployeeId, Name, ManagerId), where ManagerId points to another EmployeeId:

```sql
SELECT e.Name AS Employee,
       m.Name AS Manager
FROM Employees AS e
LEFT JOIN Employees AS m
       ON m.EmployeeId = e.ManagerId;
```

- A self join is just a normal join where both sides are the same table.
- LEFT JOIN keeps the top boss, whose ManagerId is NULL; an inner join would drop them.
- For the full chain of managers, use a recursive CTE instead.

## Q: Write a query that lists customers who have never placed an order.
Use NOT EXISTS to keep customers with no matching row in Orders.

Sample tables Customers(CustomerId, Name) and Orders(OrderId, CustomerId, OrderDate):

```sql
SELECT c.CustomerId, c.Name
FROM Customers AS c
WHERE NOT EXISTS (
    SELECT 1 FROM Orders AS o
    WHERE o.CustomerId = c.CustomerId
);
```

A LEFT JOIN with `WHERE o.OrderId IS NULL` gives the same result. NOT EXISTS reads more clearly as "no order exists" and avoids the NULL trap that NOT IN has. SQL Server usually builds an efficient anti-semi join plan for it.

## Q: Why does adding a WHERE filter on the right table turn my LEFT JOIN into an inner join?
For unmatched rows the right table's columns are NULL, and a WHERE condition such as `o.Status = 'Paid'` is never true for NULL, so those rows are removed.

Move the condition into the ON clause to filter only which rows are matched:

```sql
SELECT c.Name, o.OrderId
FROM Customers AS c
LEFT JOIN Orders AS o
       ON o.CustomerId = c.CustomerId
      AND o.Status = 'Paid';
```

Now every customer appears, with paid orders where they exist and NULL otherwise. Rule of thumb: conditions on the preserved (left) table go in WHERE, conditions on the optional (right) table go in ON.

## Q: What is the difference between UNION and UNION ALL?
UNION combines two result sets and removes duplicate rows, while UNION ALL keeps every row, including duplicates.

- Removing duplicates needs a sort or hash step, so UNION is slower.
- If the inputs cannot overlap, such as this year's and last year's archive tables, use UNION ALL.
- Use UNION only when you really want distinct rows.

Both need the same number of columns in the same order with compatible types, and the column names come from the first query. ORDER BY can appear only once, at the end, and sorts the combined result.

## Q: What do INTERSECT and EXCEPT do in SQL?
INTERSECT returns distinct rows found in both queries, and EXCEPT returns distinct rows from the first query that are not in the second.

```sql
-- customers who bought in 2025 but not in 2026
SELECT CustomerId FROM Orders WHERE YEAR(OrderDate) = 2025
EXCEPT
SELECT CustomerId FROM Orders WHERE YEAR(OrderDate) = 2026;
```

- Like UNION, both queries need matching columns.
- Unlike `=` in a WHERE clause, these operators treat two NULLs as equal, which makes them handy for comparing whole rows between two tables.
- Results are de-duplicated, so they behave like sets.

## Q: What is a correlated subquery?
A correlated subquery is a subquery that refers to a column of the outer query, so logically it is evaluated once for each outer row.

```sql
SELECT p.Name, p.Price, p.CategoryId
FROM Products AS p
WHERE p.Price > (SELECT AVG(p2.Price)
                 FROM Products AS p2
                 WHERE p2.CategoryId = p.CategoryId);
```

This finds products priced above their own category's average. The optimizer often rewrites such queries into joins, so they are not always slow, but on large tables check the execution plan. A window function, `AVG(Price) OVER (PARTITION BY CategoryId)`, can often do the same job in one pass.

## Q: When should I use a subquery instead of a join?
Use a subquery when you only need to filter or compare, and a join when you need columns from the other table in the output.

- "Customers who have any order" is a filter, so `WHERE EXISTS (subquery)` fits and never duplicates customers.
- "Customers with their order dates" needs order columns, so join.
- A join to a one-to-many table repeats the parent row, which is a common source of double-counted totals.

Performance is usually similar because the optimizer transforms both forms. Pick the version that states your intent most clearly, then check the plan if it is slow.

## Q: What is the difference between EXISTS and IN with a subquery?
EXISTS checks whether at least one matching row exists, while IN checks whether a value appears in the list the subquery returns.

- EXISTS can stop at the first match and works with correlated, multi-column conditions.
- For positive checks, SQL Server usually produces the same plan for both, so speed is often equal.
- The big difference is NOT IN versus NOT EXISTS: NOT IN returns nothing if the subquery yields a NULL, while NOT EXISTS behaves as expected.
- IN with a short literal list, like `IN (1, 2, 3)`, is perfectly fine.

Prefer EXISTS and NOT EXISTS for subqueries.

## Q: What is a CTE in SQL Server?
A CTE (common table expression) is a named, temporary result set defined with WITH and used by the single statement that follows it.

```sql
WITH RecentOrders AS (
    SELECT CustomerId, Total
    FROM Orders
    WHERE OrderDate >= '2026-01-01'
)
SELECT CustomerId, SUM(Total) AS Spent
FROM RecentOrders
GROUP BY CustomerId;
```

- It makes long queries readable by splitting them into named steps.
- It is not stored; SQL Server inlines it into the query, and referencing it twice can run it twice.
- If the statement before WITH is not ended, add a semicolon first.

## Q: When should I use a temp table instead of a CTE?
Use a temp table when an intermediate result is expensive, reused several times, or large enough to need its own statistics or index; use a CTE for readability within one statement.

- A CTE is re-evaluated each time it is referenced, because it is only a named query.
- A temp table is materialized once in tempdb and can be indexed.
- A temp table lets the optimizer see real row counts, which can fix bad plans in long multi-step queries.
- A CTE has no overhead of writing data and is simpler when the result is used once.

## Q: What is a recursive CTE, and how would I use one for an org chart?
A recursive CTE references itself: an anchor query returns the starting rows, and a recursive query joined with UNION ALL repeatedly adds the next level until no new rows appear.

```sql
WITH OrgChart AS (
    SELECT EmployeeId, Name, ManagerId, 0 AS Level
    FROM Employees WHERE ManagerId IS NULL
    UNION ALL
    SELECT e.EmployeeId, e.Name, e.ManagerId, oc.Level + 1
    FROM Employees AS e
    JOIN OrgChart AS oc ON e.ManagerId = oc.EmployeeId
)
SELECT * FROM OrgChart ORDER BY Level, Name;
```

It suits hierarchies such as categories, folders and bill of materials.

## Q: What is a window function in SQL?
A window function calculates a value across a set of related rows, called the window, while still returning every individual row.

- It uses the OVER clause: `SUM(Total) OVER (PARTITION BY CustomerId)`.
- PARTITION BY splits rows into groups; ORDER BY inside OVER sets the order within each group.
- Unlike GROUP BY, rows are not collapsed, so you can show a detail row next to its group total.

```sql
SELECT OrderId, CustomerId, Total,
       SUM(Total) OVER (PARTITION BY CustomerId) AS CustomerTotal
FROM Orders;
```

Window functions can only appear in SELECT and ORDER BY, not in WHERE.

## Q: What is the difference between ROW_NUMBER, RANK and DENSE_RANK?
All three number rows by an ORDER BY, but they handle ties differently.

For scores 100, 90, 90, 80:

- `ROW_NUMBER()` gives 1, 2, 3, 4. Ties get different numbers, chosen arbitrarily unless the ORDER BY is unique.
- `RANK()` gives 1, 2, 2, 4. Ties share a rank and leave a gap.
- `DENSE_RANK()` gives 1, 2, 2, 3. Ties share a rank with no gap.

Use ROW_NUMBER to pick exactly one row per group or to remove duplicates, RANK for competition-style places, and DENSE_RANK for questions like "the third highest distinct value".

## Q: Write a query that returns the latest order for each customer.
Number each customer's orders from newest to oldest with ROW_NUMBER, then keep row 1.

Sample table Orders(OrderId, CustomerId, OrderDate, Total):

```sql
WITH Ranked AS (
    SELECT OrderId, CustomerId, OrderDate, Total,
           ROW_NUMBER() OVER (PARTITION BY CustomerId
                              ORDER BY OrderDate DESC, OrderId DESC) AS rn
    FROM Orders
)
SELECT OrderId, CustomerId, OrderDate, Total
FROM Ranked
WHERE rn = 1;
```

OrderId DESC breaks ties when a customer has two orders at the same time. An index on (CustomerId, OrderDate DESC) helps this query a lot on large tables.

## Q: How do the LAG and LEAD functions work?
LAG reads a value from a previous row and LEAD reads one from a following row, within the order you define in OVER.

```sql
SELECT SaleDate, Amount,
       LAG(Amount) OVER (ORDER BY SaleDate) AS PrevAmount,
       Amount - LAG(Amount, 1, 0) OVER (ORDER BY SaleDate) AS Change
FROM DailySales;
```

- The second argument is how many rows back or forward to look (default 1).
- The third is the default when no such row exists; otherwise you get NULL.
- Add PARTITION BY to restart per group, such as per product.

They replace old self joins on "previous row" and are much faster.

## Q: Write a query that calculates a running total of sales by date.
Use SUM as a window function with ORDER BY and a ROWS frame.

Sample table DailySales(SaleDate, Amount), one row per day:

```sql
SELECT SaleDate, Amount,
       SUM(Amount) OVER (ORDER BY SaleDate
                         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
           AS RunningTotal
FROM DailySales
ORDER BY SaleDate;
```

- Add `PARTITION BY StoreId` inside OVER to restart the total for each store.
- Add `PARTITION BY YEAR(SaleDate)` for a year-to-date total.
- This runs in a single pass, far faster than the old correlated subquery approach.

## Q: Why should I write ROWS instead of relying on the default frame for running totals?
With ORDER BY and no frame, SQL Server uses `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, which treats rows with equal sort values as one step and can give surprising totals.

- If two rows share the same date, RANGE adds both amounts to each row, so the running total jumps instead of rising row by row.
- In SQL Server, RANGE also uses a slower on-disk worktable, while ROWS can use a faster in-memory one.
- Writing `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` explicitly gives row-by-row results and better performance.

Make the ORDER BY unique as well, so the result is deterministic.

## Q: How is PARTITION BY in a window function different from GROUP BY?
GROUP BY returns one row per group, while PARTITION BY computes per group but keeps every detail row.

With an Employees table:

```sql
SELECT Name, DepartmentId, Salary,
       AVG(Salary) OVER (PARTITION BY DepartmentId) AS DeptAvg,
       Salary - AVG(Salary) OVER (PARTITION BY DepartmentId) AS DiffFromAvg
FROM Employees;
```

This shows each employee next to their department average, which GROUP BY alone cannot do without joining back to an aggregated subquery. Use GROUP BY for summary reports and PARTITION BY when you need both the detail and the group value.

## Q: What is the CASE expression in SQL?
CASE returns a value based on conditions, like an if-else that you can use inside SELECT, WHERE, ORDER BY or GROUP BY.

- Searched form: `CASE WHEN Qty > 100 THEN 'Bulk' ELSE 'Normal' END`.
- Simple form: `CASE Status WHEN 1 THEN 'Open' WHEN 2 THEN 'Closed' END`.
- Conditions are checked in order and the first true one wins.
- Without ELSE, unmatched rows get NULL.

All branches must return compatible data types, or SQL Server converts them and may raise a conversion error. CASE is an expression, not a statement, so it cannot run different queries.

## Q: Write a query that labels each order as Small, Medium or Large based on its total.
Use a searched CASE expression with ranges, checking from one end to the other.

Sample table Orders(OrderId, Total): under 100 is Small, 100 to 999.99 is Medium, 1000 or more is Large.

```sql
SELECT OrderId, Total,
       CASE
           WHEN Total < 100  THEN 'Small'
           WHEN Total < 1000 THEN 'Medium'
           ELSE 'Large'
       END AS SizeBand
FROM Orders;
```

Because CASE stops at the first true condition, the second check does not need `Total >= 100`. You can group by the same CASE expression to count orders in each band.

## Q: How do I count rows per status in one row using conditional aggregation?
Put a CASE expression inside SUM or COUNT so each aggregate counts only the rows that match its condition.

Sample table Tickets(TicketId, Status, CreatedDate):

```sql
SELECT
    SUM(CASE WHEN Status = 'Open'   THEN 1 ELSE 0 END) AS OpenCount,
    SUM(CASE WHEN Status = 'Closed' THEN 1 ELSE 0 END) AS ClosedCount,
    COUNT(*)                                           AS TotalCount
FROM Tickets
WHERE CreatedDate >= '2026-01-01';
```

This scans the table once instead of running three separate queries. Add `GROUP BY` a column, such as an assignee, to get one summary row per person. It is often simpler than the PIVOT operator.

## Q: What is a primary key?
A primary key is the column or set of columns that uniquely identifies each row in a table, and it can never be NULL.

- A table can have only one primary key.
- SQL Server enforces it with a unique index, and by default creates it as the clustered index.
- A good key is small, stable and never reused, such as an INT IDENTITY.

```sql
CREATE TABLE Customers (
    CustomerId int IDENTITY(1,1) NOT NULL,
    Email      nvarchar(256) NOT NULL,
    CONSTRAINT PK_Customers PRIMARY KEY (CustomerId)
);
```

Naming constraints explicitly makes later changes and error messages easier to read.

## Q: What is a foreign key, and what does it protect against?
A foreign key is a column that must match a primary key or unique key value in another table, which keeps relationships between tables valid.

- It stops you inserting an order for a customer that does not exist.
- It stops you deleting a customer who still has orders, unless you choose a cascade rule.
- NULL is allowed in a foreign key column unless it is NOT NULL, meaning "no parent".

```sql
ALTER TABLE Orders
ADD CONSTRAINT FK_Orders_Customers
    FOREIGN KEY (CustomerId) REFERENCES Customers (CustomerId);
```

SQL Server does not index foreign key columns automatically, so add an index on Orders.CustomerId for joins and deletes.

## Q: What is the difference between a primary key and a unique constraint?
Both prevent duplicate values, but a table has one primary key that allows no NULLs, while it can have many unique constraints.

- A primary key identifies the row and is the usual target of foreign keys.
- A unique constraint protects other business rules, such as one account per email.
- In SQL Server, a unique constraint allows exactly one NULL, because it treats NULLs as equal. Use a filtered unique index, `WHERE Col IS NOT NULL`, to allow many NULLs.
- Foreign keys can reference a unique constraint as well.

Both are enforced by a unique index behind the scenes.

## Q: What do ON DELETE CASCADE and ON DELETE SET NULL do on a foreign key?
They tell SQL Server what to do with child rows when the parent row is deleted: CASCADE deletes the children, and SET NULL sets their foreign key to NULL.

- The default, NO ACTION, blocks deleting a parent that still has children.
- CASCADE suits true parts, such as order lines of an order.
- SET NULL suits optional links, such as an employee whose manager left.

Use CASCADE carefully: one delete can silently remove thousands of rows across several tables. SQL Server also refuses cascade paths that could reach the same table in more than one way.

## Q: What is a CHECK constraint?
A CHECK constraint is a rule on a table that every inserted or updated row must satisfy, otherwise the statement fails.

```sql
ALTER TABLE Products
ADD CONSTRAINT CK_Products_Price CHECK (Price >= 0);

ALTER TABLE Bookings
ADD CONSTRAINT CK_Bookings_Dates CHECK (EndDate > StartDate);
```

- It protects data no matter which application writes to the table.
- A row passes if the condition is TRUE or UNKNOWN, so NULL values pass unless the column is NOT NULL.
- It can compare columns in the same row but should not look at other tables.

## Q: Should I use INT IDENTITY or a GUID as a primary key in SQL Server?
INT or BIGINT IDENTITY is usually the better clustered key, because it is small and always increasing; choose a GUID when IDs must be created outside the database or be hard to guess.

- A GUID takes 16 bytes against 4 or 8, and every nonclustered index copies the clustered key, so indexes grow.
- Random GUIDs from NEWID() insert all over the index, causing page splits and fragmentation.
- NEWSEQUENTIALID() or sequential GUIDs created in the app reduce that problem.

A common compromise is an INT clustered key for joins plus a unique GUID column for public URLs.

## Q: What is the difference between VARCHAR and NVARCHAR in SQL Server?
VARCHAR stores text in a single-byte code page based on the collation, while NVARCHAR stores Unicode, so it can hold any language.

- NVARCHAR uses 2 bytes per character for most text, so the same English data takes about twice the space.
- Use NVARCHAR for names, addresses and user input that may contain non-English characters.
- Prefix Unicode literals with N, such as `N'Zürich'`, or characters may be lost.
- Keep column and parameter types the same, because comparing a VARCHAR column with an NVARCHAR value can force a conversion that blocks index seeks.

## Q: When should I use VARCHAR(MAX) or NVARCHAR(MAX)?
Use MAX types only when values can really exceed 8,000 bytes, such as long documents or JSON blobs; otherwise choose a realistic length like NVARCHAR(200).

- MAX columns can hold up to about 2 GB.
- They cannot be key columns of an index.
- Large values are stored off the data page, which adds reads.
- The declared size feeds memory grants, so oversized columns can waste memory in sorts.

A realistic length also documents the data and blocks junk input, such as a 50,000-character "first name".

## Q: Why should I use DATETIME2 instead of DATETIME in SQL Server?
DATETIME2 has a larger date range, configurable precision down to 100 nanoseconds, and exact values, while DATETIME rounds to about 3 milliseconds.

- DATETIME starts at the year 1753; DATETIME2 starts at year 1.
- DATETIME rounds milliseconds to steps of .000, .003 or .007, which can break equality checks.
- DATETIME2(3) uses less storage than DATETIME and still keeps milliseconds.

Use DATE when you need no time part. Use DATETIMEOFFSET when you must keep the time zone offset, or store all times in UTC with DATETIME2 and `SYSUTCDATETIME()`.

## Q: What is the difference between DECIMAL and FLOAT, and which should store money?
DECIMAL stores exact numbers with a fixed precision and scale, while FLOAT stores approximate binary values; use DECIMAL for money.

- `DECIMAL(19,4)` means up to 19 digits total, 4 after the decimal point.
- FLOAT cannot represent many decimal fractions exactly, so sums of prices can come out as 0.30000000000000004.
- FLOAT suits scientific measurements where tiny errors are acceptable and the range is huge.

```sql
DECLARE @f float = 0.1, @d decimal(10,2) = 0.1;
SELECT @f + 0.2 AS FloatSum, @d + 0.2 AS DecimalSum;
```

In C#, map DECIMAL to `decimal`, not `double`.

## Q: Why does WHERE OrderDate = '2026-01-15' miss rows when OrderDate is a DATETIME2 column?
The literal means midnight exactly, so any order with a time later that day does not match.

Use a half-open date range instead:

```sql
SELECT OrderId, OrderDate
FROM Orders
WHERE OrderDate >= '2026-01-15'
  AND OrderDate <  '2026-01-16';
```

- This catches every time of the day, at any precision.
- It is SARGable, so an index on OrderDate can be used.
- Avoid `BETWEEN '2026-01-15' AND '2026-01-15 23:59:59'`, which misses fractions of the last second.

## Q: What is a view in SQL Server?
A view is a saved SELECT query with a name that you can query like a table, while it stores no data itself.

```sql
CREATE VIEW dbo.ActiveCustomers
AS
SELECT CustomerId, Name, Email
FROM dbo.Customers
WHERE IsActive = 1;
```

- It hides complex joins and gives a stable shape to reports.
- It can limit exposure by granting permission on the view but not the base tables.
- The optimizer expands the view into the outer query, so a view adds no speed by itself.

Avoid stacking views on views; deeply nested views produce plans that are hard to tune.

## Q: What is the difference between a stored procedure and a function in SQL Server?
A stored procedure is called with EXEC and can change data and return several result sets, while a function returns a value or table and can be used inside a query.

- Procedures can run INSERT, UPDATE, DELETE, manage transactions and use TRY/CATCH.
- Functions cannot change database state and cannot call procedures.
- A table-valued function can be used in FROM and joined; a procedure cannot.
- Procedures support output parameters and return codes.

Use procedures for actions and business operations, and inline table-valued functions for reusable query logic that you want to filter or join.

## Q: Why are scalar user-defined functions often slow in SQL Server?
A scalar function has traditionally run once per row and blocked parallel plans, while an inline table-valued function is expanded into the query like a view.

- A scalar function in WHERE or SELECT over a million rows means a million calls.
- The optimizer also cannot see inside it to estimate costs well.
- SQL Server 2019 added automatic inlining for many simple scalar functions, but not all qualify.

```sql
CREATE FUNCTION dbo.OrderTotals (@CustomerId int)
RETURNS TABLE
AS RETURN
    SELECT SUM(Total) AS Spent
    FROM dbo.Orders WHERE CustomerId = @CustomerId;
```

Call it with CROSS APPLY to get set-based performance.

## Q: What is a trigger in SQL Server, and why should I be careful with triggers?
A trigger is code that runs automatically when an INSERT, UPDATE or DELETE happens on a table, inside the same transaction.

Reasons for care:

- It is hidden, so developers reading application code do not see the extra work.
- It runs inside the caller's transaction, so slow trigger code holds locks longer and can cause blocking.
- Triggers can fire other triggers, making behaviour hard to follow.
- Errors in the trigger roll back the original statement.

Good uses are simple audit logging and enforcing rules that constraints cannot express. Keep them short, set-based and documented.

## Q: Why does my trigger work for one row but break when an UPDATE changes many rows?
SQL Server fires a trigger once per statement, not once per row, so code that reads a single value from the inserted table only handles one row.

Wrong pattern: `SELECT @Id = Id FROM inserted;` then using @Id. Treat inserted and deleted as tables instead:

```sql
CREATE TRIGGER trg_Products_Audit ON dbo.Products
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.PriceAudit (ProductId, OldPrice, NewPrice, ChangedAt)
    SELECT d.ProductId, d.Price, i.Price, SYSUTCDATETIME()
    FROM inserted AS i
    JOIN deleted AS d ON d.ProductId = i.ProductId
    WHERE i.Price <> d.Price;
END;
```

## Q: What is the difference between DELETE, TRUNCATE and DROP?
DELETE removes chosen rows, TRUNCATE removes all rows quickly, and DROP removes the whole table including its structure.

- DELETE accepts WHERE, logs each row, fires DELETE triggers and keeps the identity counter.
- TRUNCATE has no WHERE, logs only page deallocations, resets the identity seed and fires no triggers.
- TRUNCATE fails if another table's foreign key references the table.
- DROP deletes the table definition, data, indexes and permissions.

In SQL Server, both DELETE and TRUNCATE can be rolled back inside an explicit transaction. Use DELETE in batches for very large purges to keep the log small.

## Q: How do I write a safe transaction with error handling in T-SQL?
Wrap the statements in BEGIN TRANSACTION and COMMIT inside TRY/CATCH, rolling back in CATCH if a transaction is open.

```sql
SET XACT_ABORT ON;
BEGIN TRY
    BEGIN TRANSACTION;
    UPDATE Accounts SET Balance -= 100 WHERE AccountId = 1;
    UPDATE Accounts SET Balance += 100 WHERE AccountId = 2;
    COMMIT TRANSACTION;
END TRY
BEGIN CATCH
    IF @@TRANCOUNT > 0 ROLLBACK TRANSACTION;
    THROW;
END CATCH;
```

THROW re-raises the original error so the caller knows it failed. Keep transactions short; never wait for user input while one is open.

## Q: What does SET XACT_ABORT ON do in SQL Server?
With XACT_ABORT ON, any runtime error rolls back the whole open transaction and stops the batch, instead of only failing the single statement.

- With it OFF, many errors, such as a constraint violation, fail one statement while the transaction stays open, so later statements still commit.
- It also protects you when a client times out: the transaction is rolled back instead of being left open, holding locks.

Turning it on at the start of every procedure that uses transactions is a widely recommended habit. Combine it with TRY/CATCH for logging and clean error messages.

## Q: What transaction isolation levels does SQL Server support?
SQL Server supports READ UNCOMMITTED, READ COMMITTED (the default), REPEATABLE READ, SERIALIZABLE and SNAPSHOT.

- READ UNCOMMITTED: can read uncommitted changes (dirty reads).
- READ COMMITTED: reads only committed data, but rows may change between reads.
- REPEATABLE READ: rows you read cannot change until you finish, but new rows can appear.
- SERIALIZABLE: also blocks new matching rows, the strictest and most blocking.
- SNAPSHOT: reads a consistent version of data from when the transaction began, without blocking writers.

Higher isolation means fewer anomalies but more locking. Set it with `SET TRANSACTION ISOLATION LEVEL`.

## Q: What is READ COMMITTED SNAPSHOT isolation in SQL Server?
READ COMMITTED SNAPSHOT (RCSI) is a database option that makes READ COMMITTED read the last committed version of a row instead of waiting for writers' locks.

- Old row versions are kept in tempdb's version store.
- Readers no longer block writers and writers no longer block readers, which removes much blocking.
- Writers still block other writers.
- It costs extra tempdb space and a small overhead on updates.

```sql
ALTER DATABASE Shop SET READ_COMMITTED_SNAPSHOT ON;
```

Azure SQL Database enables it by default. It is often a better fix for blocking than sprinkling NOLOCK hints.

## Q: What are the risks of using WITH (NOLOCK) in queries?
NOLOCK reads data without waiting for locks, so it can return dirty, missing or duplicated rows, and even fail with errors.

- Dirty reads: you may see changes that are later rolled back.
- If pages split during the scan, rows can be read twice or skipped.
- It is the same as READ UNCOMMITTED for that table.

It is acceptable for rough monitoring queries where accuracy does not matter. For financial totals or anything users rely on, do not use it. If blocking is the real problem, consider READ COMMITTED SNAPSHOT, better indexes and shorter transactions.

## Q: What are dirty reads, non-repeatable reads and phantom reads?
They are three concurrency problems that different isolation levels allow or prevent.

- Dirty read: you read another transaction's uncommitted change, which may be rolled back. Allowed only in READ UNCOMMITTED.
- Non-repeatable read: you read a row twice in one transaction and get different values because someone updated it in between. Prevented from REPEATABLE READ upward.
- Phantom read: you run the same range query twice and new rows appear, inserted by another transaction. Prevented by SERIALIZABLE and SNAPSHOT.

Choose the lowest isolation level that keeps your specific business logic correct.

## Q: What common lock types does SQL Server use?
SQL Server mainly uses shared (S) locks for reading, exclusive (X) locks for changing data, and update (U) locks while finding rows it is about to change.

- Shared locks are compatible with each other, so many readers can read together.
- Exclusive locks block both readers and writers, under locking READ COMMITTED.
- Update locks prevent a common deadlock in which two readers both try to upgrade to exclusive.
- Intent locks on the page and table signal that lower-level locks exist.

Locks can be taken on rows, pages or whole tables. Use `sys.dm_tran_locks` to see current locks.

## Q: What is a deadlock, and how does SQL Server resolve it?
A deadlock happens when two sessions each hold a lock the other needs, so neither can continue; SQL Server detects it and kills one session as the victim.

- The victim's transaction is rolled back and receives error 1205.
- SQL Server usually picks the transaction that is cheapest to roll back.
- The other session then continues normally.

Example: session A updates Orders then Customers, while session B updates Customers then Orders. Applications should catch error 1205 and retry the transaction a few times. Deadlock graphs from the system_health Extended Events session show which statements were involved.

## Q: How can I reduce deadlocks in a SQL Server application?
Access tables in the same order everywhere, keep transactions short, and index well so statements lock fewer rows.

- Same order: if every procedure updates Customers before Orders, circular waits cannot form.
- Short transactions: do no slow work, such as API calls, while a transaction is open.
- Good indexes turn scans into seeks, so fewer rows are locked.
- Row versioning (RCSI or SNAPSHOT) removes reader-writer deadlocks.
- Add retry logic for error 1205, because deadlocks cannot be fully prevented.

Capture deadlock graphs to find the actual statements before guessing.

## Q: How do I implement optimistic concurrency in SQL Server with a rowversion column?
Add a rowversion column, read it with the row, and include it in the UPDATE's WHERE clause; if no row is updated, someone else changed the data first.

```sql
ALTER TABLE Products ADD RowVer rowversion;

UPDATE Products
SET Price = @NewPrice
WHERE ProductId = @ProductId
  AND RowVer = @OriginalRowVer;

IF @@ROWCOUNT = 0
    THROW 50001, 'Product was changed by another user.', 1;
```

- SQL Server updates the rowversion value automatically on every change.
- No locks are held while the user edits.
- In EF Core, mark the property with `[Timestamp]` to get this check automatically.

## Q: What is an execution plan, and how do I view one in SQL Server?
An execution plan is the step-by-step strategy SQL Server chooses to run a query, showing which indexes it uses, how it joins tables and estimated costs.

- In SQL Server Management Studio, press Ctrl+M (Include Actual Execution Plan) before running the query.
- The estimated plan is a guess before running; the actual plan adds real row counts.
- Compare estimated and actual rows: a big gap often points to stale statistics or parameter sniffing.

Read plans from right to left. Look first for expensive scans on large tables, key lookups repeated many times, warnings and sorts that spill to tempdb.

## Q: What is the difference between an index seek and an index scan?
A seek jumps straight to the matching rows using the index's sorted order, while a scan reads the whole index or table from start to end.

- Seeks are ideal for selective filters such as `WHERE CustomerId = 42`.
- Scans are normal and even best when you need most of the rows.
- A scan on a huge table for a query returning a few rows usually signals a missing index or a non-SARGable filter.

Check the "Number of Rows Read" against "Actual Number of Rows" in the plan operator; a big difference means wasted reading.

## Q: What does SARGable mean in SQL Server?
SARGable (Search ARGument able) means a WHERE condition is written so SQL Server can use an index seek to find matching rows.

Non-SARGable patterns wrap the column in a function or expression:

- `WHERE YEAR(OrderDate) = 2026`
- `WHERE LEFT(LastName, 3) = 'Smi'`
- `WHERE Price * 1.2 > 100`
- `WHERE ISNULL(Status, '') = 'Open'`

SARGable versions keep the column bare:

- `WHERE OrderDate >= '2026-01-01' AND OrderDate < '2027-01-01'`
- `WHERE LastName LIKE 'Smi%'`
- `WHERE Price > 100 / 1.2`

A leading wildcard, such as `LIKE '%son'`, is also non-SARGable.

## Q: Why is WHERE YEAR(OrderDate) = 2026 slow on a large table, and how do I fix it?
The function must run on every row's OrderDate before comparing, so SQL Server cannot seek in the OrderDate index and scans the table instead.

Rewrite it as a range on the bare column:

```sql
SELECT OrderId, OrderDate, Total
FROM Orders
WHERE OrderDate >= '2026-01-01'
  AND OrderDate <  '2027-01-01';
```

Now an index on OrderDate supports a seek that reads only 2026 rows. The same idea applies to `CONVERT(date, OrderDate) = @Day`: write `>= @Day AND < DATEADD(day, 1, @Day)` instead, which works safely for every type.

## Q: What is a covering index?
A covering index contains every column a query needs, so SQL Server answers the query from the index alone without visiting the base table.

```sql
CREATE NONCLUSTERED INDEX IX_Orders_Customer_Date
ON dbo.Orders (CustomerId, OrderDate)
INCLUDE (Total, Status);
```

- Key columns, inside the parentheses, are sorted and used for seeking.
- INCLUDE columns are stored only at the leaf level, just to be returned.
- This index covers `SELECT OrderDate, Total, Status FROM Orders WHERE CustomerId = @Id`.

Do not include every column in every index; each one adds storage and slows writes.

## Q: How should I choose the column order in a composite index?
Put columns used with equality filters first, then a column used for a range or sort, because an index can only seek on a leading prefix of its keys.

- An index on (CustomerId, OrderDate) helps `WHERE CustomerId = 5 AND OrderDate > '2026-01-01'`.
- The same index barely helps `WHERE OrderDate > '2026-01-01'` alone, because OrderDate is not first.
- After a range column, later key columns cannot be used for seeking.

Design indexes from your most important queries, not from column selectivity alone. One well-ordered index can often serve several queries that share the same leading column.

## Q: What is a key lookup in an execution plan, and how do I remove it?
A key lookup happens when a nonclustered index finds the rows but lacks some selected columns, so SQL Server fetches them from the clustered index for each row.

- A few lookups are cheap.
- Thousands of lookups are expensive, and the optimizer may then choose a full scan instead.

Fix it by adding the missing columns to the index's INCLUDE list:

```sql
CREATE INDEX IX_Orders_Status
ON dbo.Orders (Status)
INCLUDE (OrderDate, Total)
WITH (DROP_EXISTING = ON);
```

Or select fewer columns. Avoiding `SELECT *` makes covering indexes possible in the first place.

## Q: What are statistics in SQL Server, and why do they matter?
Statistics are summaries of how values are distributed in a column or index, which the optimizer uses to estimate how many rows each step will return.

- They include a histogram of up to 200 steps for the leading column.
- Good estimates lead to good choices of join type, memory grant and index.
- SQL Server creates and updates them automatically by default, but updates trigger only after many rows change.

Stale statistics are a classic cause of a query suddenly going slow after a big data load. Run `UPDATE STATISTICS dbo.Orders;` after large loads, or schedule regular maintenance.

## Q: What is parameter sniffing in SQL Server?
Parameter sniffing is when SQL Server builds a cached plan using the parameter values of the first call and reuses that plan for later calls with very different values.

- It is normally good, because compiling plans is costly.
- It hurts when data is skewed: a plan tuned for a customer with 5 orders runs badly for one with 5 million.

Options to fix it:

- `OPTION (RECOMPILE)` on the statement, compiling a fresh plan each run.
- `OPTION (OPTIMIZE FOR (@Id UNKNOWN))` to plan for average values.
- Splitting very different workloads into separate procedures.

Always confirm with actual execution plans first.

## Q: What is the difference between a temp table and a table variable in SQL Server?
Both live in tempdb, but temp tables have statistics and full index support, while table variables have limited statistics and are scoped to the batch.

- Temp table (`#Orders`): visible to nested procedures, can be indexed and altered, gives the optimizer real row estimates.
- Table variable (`@Orders`): disappears at the end of the batch, is not affected by ROLLBACK, and often gets poor row estimates.
- Recent SQL Server versions improved table variable estimates, but temp tables remain the safer choice for large data.

Use table variables for a handful of rows and temp tables for anything sizeable or joined heavily.

## Q: Why should I be careful when using MERGE in SQL Server?
MERGE is convenient for upserts, but it is not safe under concurrency by default and has a history of edge-case bugs.

- Two sessions can both see "no row" and both try to insert, causing duplicate key errors. Add `WITH (HOLDLOCK)` on the target to prevent this.
- It fails if one target row matches several source rows.
- Triggers fire once for each action type, which surprises trigger code.

Many teams prefer a simple pattern instead:

```sql
UPDATE dbo.Stock WITH (UPDLOCK, SERIALIZABLE)
SET Qty = @Qty WHERE Sku = @Sku;
IF @@ROWCOUNT = 0
    INSERT dbo.Stock (Sku, Qty) VALUES (@Sku, @Qty);
```

Run it inside a transaction.

## Q: Write a query that finds duplicate email addresses in a Users table.
Group by the email and keep groups with more than one row.

Sample table Users(UserId, Email, CreatedAt):

```sql
SELECT Email, COUNT(*) AS Copies
FROM Users
GROUP BY Email
HAVING COUNT(*) > 1
ORDER BY Copies DESC;
```

- Case differences depend on collation; most SQL Server collations are case-insensitive, so `Ana@example.com` and `ana@example.com` group together.
- To see the full duplicate rows, join this result back to Users or use `COUNT(*) OVER (PARTITION BY Email)`.

After cleaning, add a unique index on Email so duplicates cannot return.

## Q: Write a query that deletes duplicate rows but keeps one copy of each.
Number the rows within each duplicate group using ROW_NUMBER, then delete every row numbered above 1 through a CTE.

Sample table Users(UserId, Email, CreatedAt), keeping the oldest account per email:

```sql
WITH Dupes AS (
    SELECT UserId,
           ROW_NUMBER() OVER (PARTITION BY Email
                              ORDER BY CreatedAt, UserId) AS rn
    FROM Users
)
DELETE FROM Dupes
WHERE rn > 1;
```

SQL Server lets you delete through a CTE that references one table. Run the CTE with SELECT first to check which rows will go, and do it inside a transaction.

## Q: Write a query that finds the Nth highest salary from an Employees table.
Rank salaries with DENSE_RANK in descending order and keep the rank you want, so tied salaries count once.

Sample table Employees(EmployeeId, Name, Salary), N = 3:

```sql
DECLARE @N int = 3;

WITH Ranked AS (
    SELECT Name, Salary,
           DENSE_RANK() OVER (ORDER BY Salary DESC) AS rnk
    FROM Employees
)
SELECT Name, Salary
FROM Ranked
WHERE rnk = @N;
```

This returns every employee who earns the third highest distinct salary, and nothing if fewer than N distinct salaries exist. Add PARTITION BY DepartmentId to get it per department.

## Q: What is denormalization, and when is it worth the trade-off?
Denormalization deliberately stores redundant data, such as a customer name copied onto orders or a precomputed total, to make reads faster or simpler.

- Benefit: fewer joins and aggregations on hot read paths, such as dashboards.
- Cost: the same fact is stored in several places, so updates must keep them in sync.
- Risk: copies drift apart if one update path is missed.

It is worth it when reads vastly outnumber writes and measurements show joins are the bottleneck. Prefer safer forms first, such as indexed views, computed columns or a separate reporting table refreshed on a schedule.

## Q: How do I run a parameterized query with Dapper in .NET?
Write the SQL with @parameter placeholders and pass an object whose property names match, and Dapper sends real SQL parameters.

```csharp
using Dapper;
using Microsoft.Data.SqlClient;

await using var conn = new SqlConnection(connectionString);

var products = await conn.QueryAsync<Product>(
    "SELECT ProductId, Name, Price FROM Products WHERE CategoryId = @CategoryId",
    new { CategoryId = categoryId });
```

- Values never become part of the SQL text, so SQL Server can reuse one cached plan.
- Dapper maps columns to Product properties by name.
- For a list, `WHERE Id IN @Ids` is expanded automatically.

## Q: How do I call a stored procedure with parameters from ADO.NET?
Create a SqlCommand with the procedure name, set CommandType to StoredProcedure, and add typed parameters.

```csharp
await using var conn = new SqlConnection(connectionString);
await using var cmd = new SqlCommand("dbo.GetOrdersByCustomer", conn);
cmd.CommandType = CommandType.StoredProcedure;
cmd.Parameters.Add("@CustomerId", SqlDbType.Int).Value = customerId;

await conn.OpenAsync();
await using var reader = await cmd.ExecuteReaderAsync();
while (await reader.ReadAsync())
    Console.WriteLine(reader.GetInt32(0));
```

- Prefer `Parameters.Add` with an explicit SqlDbType over `AddWithValue`, which guesses types and can cause implicit conversions.
- Use the Microsoft.Data.SqlClient package for modern .NET.

## Q: Why can a VARCHAR column compared with an NVARCHAR parameter make a query slow?
SQL Server converts the VARCHAR column to NVARCHAR, because NVARCHAR has higher type precedence, and that implicit conversion on the column can prevent an efficient index seek.

- The plan shows a CONVERT_IMPLICIT warning on the column.
- .NET strings are sent as NVARCHAR by default, including from Dapper and `AddWithValue`.

Fix it by matching types:

```csharp
var rows = await conn.QueryAsync<Customer>(
    "SELECT * FROM Customers WHERE Code = @Code",
    new { Code = new DbString { Value = code, IsAnsi = true, Length = 20 } });
```

`IsAnsi = true` sends VARCHAR. In ADO.NET, use `SqlDbType.VarChar`. Or make the column NVARCHAR if it stores Unicode.

## Q: What is wrong with using SELECT * in production queries?
SELECT * returns every column, which wastes I/O and network, blocks covering indexes, and can break code when the table changes.

- Reading unused large columns, such as NVARCHAR(MAX), slows queries.
- An index can rarely cover "all columns", so SQL Server needs key lookups or full scans.
- Adding or reordering columns can break code that reads columns by position, and views with SELECT * keep their old column list until refreshed.

List only the columns you need. SELECT * is fine for quick exploration in a query window and inside `EXISTS (SELECT * ...)`, where columns are ignored.

## Q: What backup types does SQL Server offer, and how do they work together?
SQL Server offers full, differential and transaction log backups, combined according to the database's recovery model.

- Full: a complete copy of the database.
- Differential: only changes since the last full backup, which is quicker to take.
- Transaction log: all logged changes since the last log backup, enabling point-in-time restore.

Log backups require the FULL or BULK_LOGGED recovery model; in SIMPLE you can restore only to a full or differential backup. A typical plan is weekly full, daily differential and log backups every 15 minutes. Most important of all, regularly test restoring backups on another server.

## Q: What does CROSS APPLY do, and how is it different from a join?
CROSS APPLY runs a table expression once for each row of the left table, and that expression may refer to the left row's columns, which a normal join cannot do.

```sql
SELECT c.Name, lastOrders.OrderId, lastOrders.Total
FROM Customers AS c
CROSS APPLY (
    SELECT TOP (2) o.OrderId, o.Total
    FROM Orders AS o
    WHERE o.CustomerId = c.CustomerId
    ORDER BY o.OrderDate DESC
) AS lastOrders;
```

- This returns each customer's two latest orders.
- OUTER APPLY keeps customers with no orders, like a LEFT JOIN.
- APPLY is SQL Server specific; the standard equivalent is LATERAL.
