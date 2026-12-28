CREATE TABLE customers (id INT, name VARCHAR(50), city VARCHAR(50));
INSERT INTO customers (id, name, city) VALUES (1, 'Amina', 'London'), (2, 'Ben', 'Leeds'), (3, 'Carla', 'London');
CREATE TABLE orders (id INT, customer_id INT, product VARCHAR(50), amount DECIMAL(8,2), order_date DATE);
INSERT INTO orders (id, customer_id, product, amount, order_date) VALUES (1, 1, 'Desk', 220.00, '2026-01-10'), (2, 2, 'Lamp', 35.50, '2026-01-12'), (3, 1, 'Chair', 90.00, '2026-02-03'), (4, 3, 'Desk', 220.00, '2026-02-20'), (5, 2, 'Desk', 220.00, '2026-03-01');
