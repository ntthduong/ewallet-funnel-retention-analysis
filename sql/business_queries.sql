-- Activation rate theo acquisition channel: kênh nào mang về user có tỷ lệ kích hoạt cao hơn
SELECT
    u.acquisition_channel,
    COUNT(*) AS total_users,
    SUM(CASE WHEN o.first_transaction_at IS NOT NULL THEN 1 ELSE 0 END) AS activated_users,
    ROUND(
        100.0 * SUM(CASE WHEN o.first_transaction_at IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*),
        2
    ) AS activation_rate_pct
FROM dbo.users u
LEFT JOIN dbo.onboarding_events o
    ON u.user_id = o.user_id
GROUP BY u.acquisition_channel
ORDER BY activation_rate_pct DESC, total_users DESC;

-- Monthly active users, số lượng giao dịch và tổng giá trị giao dịch theo tháng
SELECT
    DATEFROMPARTS(YEAR(transaction_date), MONTH(transaction_date), 1) AS txn_month,
    COUNT(DISTINCT user_id) AS monthly_active_users,
    COUNT(*) AS total_transactions,
    SUM(amount) AS total_gmv,
    AVG(amount * 1.0) AS avg_transaction_value
FROM dbo.transactions_enriched
GROUP BY DATEFROMPARTS(YEAR(transaction_date), MONTH(transaction_date), 1)
ORDER BY txn_month;

-- Top merchants theo tổng giá trị giao dịch phát sinh
SELECT TOP 10
    m.merchant_id,
    m.merchant_name,
    COUNT(*) AS total_transactions,
    COUNT(DISTINCT t.user_id) AS unique_users,
    SUM(t.amount) AS total_gmv,
    AVG(t.amount * 1.0) AS avg_transaction_value
FROM dbo.transactions_enriched t
JOIN dbo.dim_merchants m
    ON t.merchant_id = m.merchant_id
GROUP BY m.merchant_id, m.merchant_name
ORDER BY total_gmv DESC;

-- Merchant category: nhóm merchant nào đóng góp nhiều giao dịch và tổng giao dịch lớn nhất
SELECT
    m.merchant_category,
    COUNT(*) AS total_transactions,
    COUNT(DISTINCT t.user_id) AS unique_users,
    SUM(t.amount) AS total_gmv,
    ROUND(100.0 * SUM(t.amount) / SUM(SUM(t.amount)) OVER (), 2) AS gmv_share_pct
FROM dbo.transactions_enriched t
JOIN dbo.dim_merchants m
    ON t.merchant_id = m.merchant_id
GROUP BY m.merchant_category
ORDER BY total_gmv DESC;

-- Hiệu quả theo payment method: phương thức thanh toán nào được dùng nhiều và tạo nhiều giá trị hơn
SELECT
    payment_method,
    COUNT(*) AS total_transactions,
    COUNT(DISTINCT user_id) AS unique_users,
    SUM(amount) AS total_gmv,
    AVG(amount * 1.0) AS avg_transaction_value
FROM dbo.transactions_enriched
GROUP BY payment_method
ORDER BY total_gmv DESC;