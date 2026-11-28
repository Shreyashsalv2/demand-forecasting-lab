-- Clean raw transactions and aggregate them to product x week.
-- Input: a table or view called `raw` with the Online Retail II columns.
WITH typed AS (
    SELECT DISTINCT                                   -- the raw file contains exact duplicate lines
        CAST(Invoice AS VARCHAR)            AS invoice,
        CAST(StockCode AS VARCHAR)          AS stock_code,
        CAST(Description AS VARCHAR)        AS description,
        CAST(Quantity AS BIGINT)            AS quantity,
        CAST(InvoiceDate AS TIMESTAMP)      AS invoice_ts,
        CAST(Price AS DOUBLE)               AS price,
        CAST("Customer ID" AS DOUBLE)       AS customer_id,
        CAST(Country AS VARCHAR)            AS country
    FROM raw
),
cancellations AS (                                    -- invoice numbers starting with C reverse earlier orders
    SELECT stock_code, customer_id, -quantity AS quantity, invoice_ts
    FROM typed
    WHERE invoice LIKE 'C%'
),
sales AS (
    SELECT t.*
    FROM typed t
    WHERE t.invoice NOT LIKE 'C%'
      AND t.quantity > 0
      AND t.price > 0
      AND regexp_matches(t.stock_code, '^[0-9]{5}[A-Za-z]{0,2}$')   -- real products, not postage, fees or adjustments
      AND NOT EXISTS (                                -- drop orders that were later cancelled in full
          SELECT 1 FROM cancellations c
          WHERE c.stock_code = t.stock_code
            AND c.customer_id = t.customer_id
            AND c.quantity = t.quantity
            AND c.invoice_ts >= t.invoice_ts
      )
)
SELECT
    stock_code,
    CAST(date_trunc('week', invoice_ts) AS DATE)     AS week,          -- weeks start on Monday
    SUM(quantity)                                    AS units,
    ROUND(SUM(quantity * price), 2)                  AS revenue,
    COUNT(DISTINCT invoice)                          AS orders,
    COUNT(DISTINCT customer_id)                      AS customers
FROM sales
GROUP BY stock_code, week
ORDER BY stock_code, week
