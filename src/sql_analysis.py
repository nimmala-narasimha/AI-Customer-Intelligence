
import sqlite3

# Connect to customer database
connection = sqlite3.connect("database/customers.db")

cursor = connection.cursor()

# Query 1: Count total customers
cursor.execute("SELECT COUNT(*) FROM customers")
total = cursor.fetchone()[0]

print("TOTAL CUSTOMERS:", total)

# Query 2: Count customers by churn status
cursor.execute("""
SELECT churn, COUNT(*)
FROM customers
GROUP BY churn
""")

print("\nCUSTOMER CHURN ANALYSIS:")
for row in cursor.fetchall():
    print(row)

# Query 3: Average monthly charges
cursor.execute("""
SELECT AVG(monthly_charges)
FROM customers
""")

average = cursor.fetchone()[0]

print("\nAVERAGE MONTHLY CHARGES:", round(average, 2))

# Query 4: Find customers who left
cursor.execute("""
SELECT customer_id, age, tenure, monthly_charges
FROM customers
WHERE churn = 'Yes'
""")

print("\nCUSTOMERS WHO LEFT:")
for row in cursor.fetchall():
    print(row)


# Query 5: Find customers with monthly charges above 70
cursor.execute("""
SELECT customer_id, monthly_charges
FROM customers
WHERE monthly_charges > 70
ORDER BY monthly_charges DESC
""")

print("\nCUSTOMERS PAYING ABOVE 70:")
for row in cursor.fetchall():
    print(row)


# Query 6: Churn percentage
cursor.execute("""
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers
FROM customers
""")

total, churned = cursor.fetchone()
percentage = (churned / total) * 100

print("\nSQL CHURN PERCENTAGE:", round(percentage, 2), "%")
connection.close()
