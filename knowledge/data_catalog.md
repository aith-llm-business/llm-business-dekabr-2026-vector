# Каталог данных и метрики
Источник: https://databasesample.com/datasets/real-estate-sales-sample-database — синтетический SQLite, 1k, en_US, архив v4, CC0-1.0 согласно заголовку SQL. SHA256 архива: `8752bc74358f5a35339ada6e0838cb58edac417a291547349787a63992a328b9`.

16 предметных таблиц, 2203 строки; transactions — 1000 строк, 2021-02-12–2026-07-13. PRAGMA integrity_check: ok; foreign_key_check: пусто. Периоды на границах неполные.

- transactions: transaction_id (PK), agent_id, client_id, payment_method_id, property_id, sale_price, transaction_date. Одна строка считается закрытой сделкой (отдельного статуса нет).
- properties: property_id (PK), property_type_id, price (не цена сделки), адрес и другие атрибуты.
- property_types: property_type_id (PK), type_name. Соединение transactions → properties → property_types по ключам, без размножения строк.
- agents: agent_id (PK); группируем по идентификатору агента, не передаём контакты. Не присоединяем agent_agencies: возможны несколько назначений.

Метрики: COUNT(*) — число сделок; SUM(sale_price) — суммарная стоимость; AVG(sale_price) — средняя стоимость. Округление до двух знаков. Валюта в схеме не указана; не считаем стоимость сделок доходом агентства. Вся база используется как учебный портфель, без фильтра отдельного агентства; это допущение требует согласования команды. Причинные выводы, прибыль, комиссии не определяются.
