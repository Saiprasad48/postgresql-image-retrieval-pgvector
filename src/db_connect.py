import psycopg2

def get_connection():
    conn = psycopg2.connect(
        host="localhost",
        database="imagedb",
        user="postgres",
        password="postgres"
    )
    return conn