"""
Unit tests for DBSchema, TableSchema, ColumnSchema, DDL parser, SQLite introspector, and canonical serialization.
"""

import unittest
import tempfile
import sqlite3
import sys
from pathlib import Path

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from schema_engine import DBSchema, TableSchema, ColumnSchema, ForeignKeySchema



class TestDBSchemaEngine(unittest.TestCase):

    def test_schema_manual_construction(self):
        schema = DBSchema(name="shop")
        users_table = TableSchema(
            name="users",
            columns=[
                ColumnSchema("id", "INTEGER", is_pk=True),
                ColumnSchema("email", "VARCHAR"),
            ],
            primary_keys=["id"],
        )
        orders_table = TableSchema(
            name="orders",
            columns=[
                ColumnSchema("order_id", "INTEGER", is_pk=True),
                ColumnSchema("user_id", "INTEGER"),
            ],
            primary_keys=["order_id"],
        )
        schema.add_table(users_table)
        schema.add_table(orders_table)
        schema.foreign_keys.append(ForeignKeySchema("orders", "user_id", "users", "id"))

        self.assertEqual(len(schema.tables), 2)
        self.assertIsNotNone(schema.get_table("users"))
        self.assertIsNotNone(schema.get_table("orders"))
        self.assertEqual(len(schema.foreign_keys), 1)

    def test_schema_json_roundtrip(self):
        schema = DBSchema(name="test_db")
        t = TableSchema(name="items", columns=[ColumnSchema("item_id", "INTEGER", is_pk=True)])
        schema.add_table(t)

        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "schema.json"
            schema.save_json(file_path)
            self.assertTrue(file_path.exists())

            loaded = DBSchema.load_json(file_path)
            self.assertEqual(loaded.name, "test_db")
            self.assertIn("items", loaded.tables)

    def test_from_ddl_parsing(self):
        ddl = """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL
        );
        CREATE TABLE posts (
            post_id INTEGER PRIMARY KEY,
            author_id INTEGER REFERENCES users(id),
            title TEXT
        );
        """
        schema = DBSchema.from_ddl(ddl, "blog")
        self.assertEqual(len(schema.tables), 2)
        self.assertIn("users", schema.tables)
        self.assertIn("posts", schema.tables)
        self.assertEqual(len(schema.foreign_keys), 1)
        self.assertEqual(schema.foreign_keys[0].from_table, "posts")
        self.assertEqual(schema.foreign_keys[0].to_table, "users")

    def test_from_sqlite_introspection(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.db"
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT);")
            cursor.execute("CREATE TABLE reviews (rev_id INTEGER PRIMARY KEY, prod_id INTEGER, FOREIGN KEY(prod_id) REFERENCES products(id));")
            conn.commit()
            conn.close()

            schema = DBSchema.from_sqlite(db_path)
            self.assertIn("products", schema.tables)
            self.assertIn("reviews", schema.tables)
            self.assertEqual(len(schema.foreign_keys), 1)

    def test_to_canonical_tokens(self):
        schema = DBSchema(name="canonical_test")
        schema.add_table(TableSchema("customers", [ColumnSchema("cid", "INTEGER", is_pk=True), ColumnSchema("cname", "TEXT")]))
        schema.add_table(TableSchema("invoices", [ColumnSchema("inv_id", "INTEGER", is_pk=True), ColumnSchema("cust_id", "INTEGER")]))
        schema.foreign_keys.append(ForeignKeySchema("invoices", "cust_id", "customers", "cid"))

        canon_str, sym_tab = schema.to_canonical_tokens()
        self.assertTrue(canon_str.startswith("[SCHEMA]"))
        self.assertIn("[FK]", canon_str)
        self.assertIn("[/SCHEMA]", canon_str)
        self.assertIn("<T1>", canon_str)
        self.assertIn("<T2>", canon_str)


if __name__ == "__main__":
    unittest.main()
