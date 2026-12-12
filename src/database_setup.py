print("DATABASE SETUP PROGRAM STARTED")
import pandas as pd
import sqlite3

# Read customer CSV file
data = pd.read_csv("data/customers.csv")

# Connect to SQLite database
connection = sqlite3.connect("database/customers.db")

# Store customer data in SQL table
data.to_sql("customers", connection, if_exists="replace", index=False)

print("Customer data successfully stored in SQL database!")

# Close connection
connection.close()
