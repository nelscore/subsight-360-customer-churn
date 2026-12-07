CREATE VIEW contract_churn AS
SELECT Contract AS contract, COUNT(*) AS accounts,
       SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
       AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) AS churn_rate
FROM accounts GROUP BY Contract;
