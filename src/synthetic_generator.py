import random
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass


from schema_engine import DBSchema, TableSchema, ColumnSchema, ForeignKeySchema
from tokenizer import SQLTokenizer

class SQLSyntheticGenerator:
    """
    Generates realistic relational database schemas (e-commerce, SaaS, social, healthcare, finance)
    and thousands of diverse SQL queries covering joins, aggregations, CTEs, subqueries, and window functions.
    """

    DOMAINS = [
        # Domain 1: E-Commerce
        {
            "name": "ecommerce",
            "tables": [
                TableSchema("users", [
                    ColumnSchema("id", "INTEGER", is_pk=True),
                    ColumnSchema("email", "VARCHAR"),
                    ColumnSchema("status", "VARCHAR"),
                    ColumnSchema("country", "VARCHAR"),
                    ColumnSchema("created_at", "TIMESTAMP")
                ], primary_keys=["id"]),
                TableSchema("orders", [
                    ColumnSchema("order_id", "INTEGER", is_pk=True),
                    ColumnSchema("user_id", "INTEGER"),
                    ColumnSchema("order_date", "TIMESTAMP"),
                    ColumnSchema("total_amount", "REAL"),
                    ColumnSchema("status", "VARCHAR")
                ], primary_keys=["order_id"]),
                TableSchema("order_items", [
                    ColumnSchema("item_id", "INTEGER", is_pk=True),
                    ColumnSchema("order_id", "INTEGER"),
                    ColumnSchema("product_id", "INTEGER"),
                    ColumnSchema("quantity", "INTEGER"),
                    ColumnSchema("unit_price", "REAL")
                ], primary_keys=["item_id"]),
                TableSchema("products", [
                    ColumnSchema("product_id", "INTEGER", is_pk=True),
                    ColumnSchema("category_id", "INTEGER"),
                    ColumnSchema("title", "VARCHAR"),
                    ColumnSchema("price", "REAL"),
                    ColumnSchema("stock_qty", "INTEGER")
                ], primary_keys=["product_id"]),
                TableSchema("categories", [
                    ColumnSchema("category_id", "INTEGER", is_pk=True),
                    ColumnSchema("name", "VARCHAR"),
                    ColumnSchema("slug", "VARCHAR")
                ], primary_keys=["category_id"])
            ],
            "fks": [
                ForeignKeySchema("orders", "user_id", "users", "id"),
                ForeignKeySchema("order_items", "order_id", "orders", "order_id"),
                ForeignKeySchema("order_items", "product_id", "products", "product_id"),
                ForeignKeySchema("products", "category_id", "categories", "category_id")
            ]
        },
        # Domain 2: SaaS / Auth
        {
            "name": "saas_auth",
            "tables": [
                TableSchema("organizations", [
                    ColumnSchema("org_id", "INTEGER", is_pk=True),
                    ColumnSchema("org_name", "VARCHAR"),
                    ColumnSchema("plan_type", "VARCHAR"),
                    ColumnSchema("is_active", "BOOLEAN")
                ], primary_keys=["org_id"]),
                TableSchema("accounts", [
                    ColumnSchema("account_id", "INTEGER", is_pk=True),
                    ColumnSchema("org_id", "INTEGER"),
                    ColumnSchema("email", "VARCHAR"),
                    ColumnSchema("role", "VARCHAR"),
                    ColumnSchema("last_login", "TIMESTAMP")
                ], primary_keys=["account_id"]),
                TableSchema("audit_logs", [
                    ColumnSchema("log_id", "INTEGER", is_pk=True),
                    ColumnSchema("account_id", "INTEGER"),
                    ColumnSchema("action", "VARCHAR"),
                    ColumnSchema("ip_address", "VARCHAR"),
                    ColumnSchema("logged_at", "TIMESTAMP")
                ], primary_keys=["log_id"]),
                TableSchema("invoices", [
                    ColumnSchema("invoice_id", "INTEGER", is_pk=True),
                    ColumnSchema("org_id", "INTEGER"),
                    ColumnSchema("amount_due", "REAL"),
                    ColumnSchema("paid_at", "TIMESTAMP"),
                    ColumnSchema("status", "VARCHAR")
                ], primary_keys=["invoice_id"])
            ],
            "fks": [
                ForeignKeySchema("accounts", "org_id", "organizations", "org_id"),
                ForeignKeySchema("audit_logs", "account_id", "accounts", "account_id"),
                ForeignKeySchema("invoices", "org_id", "organizations", "org_id")
            ]
        },
        # Domain 3: Healthcare / Clinic
        {
            "name": "healthcare",
            "tables": [
                TableSchema("departments", [
                    ColumnSchema("dept_id", "INTEGER", is_pk=True),
                    ColumnSchema("dept_name", "VARCHAR"),
                    ColumnSchema("floor_number", "INTEGER")
                ], primary_keys=["dept_id"]),
                TableSchema("doctors", [
                    ColumnSchema("doctor_id", "INTEGER", is_pk=True),
                    ColumnSchema("dept_id", "INTEGER"),
                    ColumnSchema("specialty", "VARCHAR"),
                    ColumnSchema("years_experience", "INTEGER")
                ], primary_keys=["doctor_id"]),
                TableSchema("patients", [
                    ColumnSchema("patient_id", "INTEGER", is_pk=True),
                    ColumnSchema("first_name", "VARCHAR"),
                    ColumnSchema("birth_date", "DATE"),
                    ColumnSchema("gender", "VARCHAR")
                ], primary_keys=["patient_id"]),
                TableSchema("appointments", [
                    ColumnSchema("appointment_id", "INTEGER", is_pk=True),
                    ColumnSchema("doctor_id", "INTEGER"),
                    ColumnSchema("patient_id", "INTEGER"),
                    ColumnSchema("app_date", "TIMESTAMP"),
                    ColumnSchema("status", "VARCHAR")
                ], primary_keys=["appointment_id"])
            ],
            "fks": [
                ForeignKeySchema("doctors", "dept_id", "departments", "dept_id"),
                ForeignKeySchema("appointments", "doctor_id", "doctors", "doctor_id"),
                ForeignKeySchema("appointments", "patient_id", "patients", "patient_id")
            ]
        },
        # Domain 4: Social / Content
        {
            "name": "social_content",
            "tables": [
                TableSchema("authors", [
                    ColumnSchema("author_id", "INTEGER", is_pk=True),
                    ColumnSchema("username", "VARCHAR"),
                    ColumnSchema("followers_count", "INTEGER"),
                    ColumnSchema("is_verified", "BOOLEAN")
                ], primary_keys=["author_id"]),
                TableSchema("posts", [
                    ColumnSchema("post_id", "INTEGER", is_pk=True),
                    ColumnSchema("author_id", "INTEGER"),
                    ColumnSchema("title", "VARCHAR"),
                    ColumnSchema("views", "INTEGER"),
                    ColumnSchema("created_at", "TIMESTAMP")
                ], primary_keys=["post_id"]),
                TableSchema("comments", [
                    ColumnSchema("comment_id", "INTEGER", is_pk=True),
                    ColumnSchema("post_id", "INTEGER"),
                    ColumnSchema("author_id", "INTEGER"),
                    ColumnSchema("rating", "INTEGER"),
                    ColumnSchema("posted_at", "TIMESTAMP")
                ], primary_keys=["comment_id"])
            ],
            "fks": [
                ForeignKeySchema("posts", "author_id", "authors", "author_id"),
                ForeignKeySchema("comments", "post_id", "posts", "post_id"),
                ForeignKeySchema("comments", "author_id", "authors", "author_id")
            ]
        }
    ]

    @classmethod
    def get_all_schemas(cls) -> List[DBSchema]:
        schemas = []
        for d in cls.DOMAINS:
            schema = DBSchema(name=d["name"])
            for t in d["tables"]:
                schema.add_table(t)
            schema.foreign_keys = list(d["fks"])
            schemas.append(schema)
        return schemas

    @classmethod
    def generate_query_for_schema(cls, schema: DBSchema) -> str:
        """Generates a syntactically and semantically valid SQL query for a specific schema."""
        query_types = [
            "simple_select", "filter_order_limit", "aggregate_group_by",
            "two_table_join", "three_table_join", "window_function",
            "cte_query", "subquery_where", "case_when"
        ]
        q_type = random.choice(query_types)
        tables = list(schema.tables.values())

        if q_type == "simple_select":
            t = random.choice(tables)
            cols = [c.name for c in random.sample(t.columns, k=random.randint(1, len(t.columns)))]
            return f"SELECT {', '.join(cols)} FROM {t.name};"

        elif q_type == "filter_order_limit":
            t = random.choice(tables)
            col_filter = random.choice(t.columns).name
            col_order = random.choice(t.columns).name
            op = random.choice(["=", "!=", ">", ">=", "<", "<=", "IS NOT NULL"])
            val = "<VAL_INT>" if op not in ("IS NOT NULL",) else ""
            where_clause = f"WHERE {col_filter} {op} {val}".strip()
            order_dir = random.choice(["ASC", "DESC"])
            limit_val = random.randint(5, 50)
            return f"SELECT * FROM {t.name} {where_clause} ORDER BY {col_order} {order_dir} LIMIT {limit_val};"

        elif q_type == "aggregate_group_by":
            t = random.choice(tables)
            num_cols = [c.name for c in t.columns if c.data_type in ("INTEGER", "REAL")]
            agg_col = random.choice(num_cols) if num_cols else t.columns[0].name
            grp_col = random.choice([c.name for c in t.columns if c.name != agg_col] or [t.columns[0].name])
            agg_fn = random.choice(["COUNT", "SUM", "AVG", "MIN", "MAX"])
            having_opt = f" HAVING {agg_fn}({agg_col}) > 10" if random.random() < 0.3 else ""
            return f"SELECT {grp_col}, {agg_fn}({agg_col}) FROM {t.name} GROUP BY {grp_col}{having_opt} ORDER BY {grp_col} ASC;"

        elif q_type == "two_table_join":
            if not schema.foreign_keys:
                t = random.choice(tables)
                return f"SELECT * FROM {t.name};"
            fk = random.choice(schema.foreign_keys)
            from_t = schema.get_table(fk.from_table)
            to_t = schema.get_table(fk.to_table)
            a1 = fk.from_table[0]
            a2 = fk.to_table[0]
            if a1 == a2:
                a2 = a2 + "2"
            col1 = f"{a1}.{random.choice(from_t.columns).name}"
            col2 = f"{a2}.{random.choice(to_t.columns).name}"
            join_type = random.choice(["JOIN", "LEFT JOIN", "INNER JOIN"])
            return (
                f"SELECT {col1}, {col2} "
                f"FROM {fk.from_table} {a1} "
                f"{join_type} {fk.to_table} {a2} ON {a1}.{fk.from_column} = {a2}.{fk.to_column} "
                f"WHERE {a1}.{fk.from_column} IS NOT NULL;"
            )

        elif q_type == "three_table_join":
            if len(schema.foreign_keys) < 2:
                return cls.generate_query_for_schema(schema)
            # Find a chain of FKs
            fk1 = schema.foreign_keys[0]
            fk2 = None
            for fk in schema.foreign_keys[1:]:
                if fk.from_table == fk1.to_table or fk.to_table == fk1.from_table or fk.from_table == fk1.from_table:
                    fk2 = fk
                    break
            if not fk2:
                fk2 = schema.foreign_keys[1]

            t1 = fk1.from_table
            t2 = fk1.to_table
            t3 = fk2.to_table if fk2.to_table != t2 else fk2.from_table
            a1, a2, a3 = "t1", "t2", "t3"
            return (
                f"SELECT {a1}.{fk1.from_column}, {a2}.{fk1.to_column}, {a3}.{fk2.to_column} "
                f"FROM {t1} {a1} "
                f"JOIN {t2} {a2} ON {a1}.{fk1.from_column} = {a2}.{fk1.to_column} "
                f"LEFT JOIN {t3} {a3} ON {a2}.{fk2.from_column} = {a3}.{fk2.to_column} "
                f"ORDER BY {a1}.{fk1.from_column} DESC;"
            )

        elif q_type == "window_function":
            t = random.choice(tables)
            cols = [c.name for c in t.columns]
            part_col = cols[0]
            order_col = cols[1] if len(cols) > 1 else cols[0]
            win_fn = random.choice(["ROW_NUMBER()", "RANK()", "DENSE_RANK()"])
            return (
                f"SELECT {', '.join(cols[:2])}, "
                f"{win_fn} OVER (PARTITION BY {part_col} ORDER BY {order_col} DESC) AS rank_val "
                f"FROM {t.name};"
            )

        elif q_type == "cte_query":
            t = random.choice(tables)
            col1 = t.columns[0].name
            col2 = t.columns[1].name if len(t.columns) > 1 else col1
            return (
                f"WITH cte_summary AS (\n"
                f"    SELECT {col1}, COUNT({col2}) AS total_count\n"
                f"    FROM {t.name}\n"
                f"    GROUP BY {col1}\n"
                f")\n"
                f"SELECT c.{col1}, c.total_count\n"
                f"FROM cte_summary c\n"
                f"WHERE c.total_count > 5\n"
                f"ORDER BY c.total_count DESC;"
            )

        elif q_type == "subquery_where":
            if not schema.foreign_keys:
                t = random.choice(tables)
                return f"SELECT * FROM {t.name};"
            fk = random.choice(schema.foreign_keys)
            return (
                f"SELECT * FROM {fk.to_table} "
                f"WHERE {fk.to_column} IN (\n"
                f"    SELECT {fk.from_column} FROM {fk.from_table} WHERE {fk.from_column} IS NOT NULL\n"
                f");"
            )

        elif q_type == "case_when":
            t = random.choice(tables)
            col = t.columns[0].name
            val_col = t.columns[1].name if len(t.columns) > 1 else col
            return (
                f"SELECT {col}, "
                f"CASE WHEN {val_col} > 100 THEN 'HIGH' WHEN {val_col} > 50 THEN 'MEDIUM' ELSE 'LOW' END AS category "
                f"FROM {t.name};"
            )

        return f"SELECT * FROM {tables[0].name};"

    @classmethod
    def generate_corpus(
        cls,
        count: Optional[int] = None,
        num_samples: int = 5000,
        seed: Optional[int] = None,
        include_schema_prefix: bool = False,
        as_string: bool = True,
    ) -> Union[str, List[str]]:
        """
        Generates a training dataset of canonicalized SQL queries.
        If include_schema_prefix is True (for v2), each sample starts with [SCHEMA] ... [/SCHEMA].
        """
        if seed is not None:
            random.seed(seed)

        target_count = count if count is not None else num_samples
        schemas = cls.get_all_schemas()
        tokenizer = SQLTokenizer()
        corpus = []

        for _ in range(target_count):
            schema = random.choice(schemas)
            raw_query = cls.generate_query_for_schema(schema)

            if include_schema_prefix:
                schema_prefix, sym_tab = schema.to_canonical_tokens()
                canon_query, _ = tokenizer.canonicalize(raw_query, known_schema=schema, symbol_table=sym_tab)
                sample = f"{schema_prefix.strip()}\n{canon_query.strip()}"
            else:
                canon_query, _ = tokenizer.canonicalize(raw_query, known_schema=schema)
                sample = canon_query.strip()

            corpus.append(sample)

        if as_string:
            return "\n\n".join(corpus)
        return corpus


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="SQL Synthetic Corpus Generator")
    parser.add_argument("--count", type=int, default=5000, help="Number of queries to generate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--schema_prefix", action="store_true", help="Include [SCHEMA] prefix for v2 training")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    args = parser.parse_args()

    corpus_text = SQLSyntheticGenerator.generate_corpus(
        count=args.count,
        seed=args.seed,
        include_schema_prefix=args.schema_prefix,
        as_string=True,
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(corpus_text)
        print(f"[OK] Saved {args.count:,} synthetic samples to: {out_path}")
    else:
        print(corpus_text[:500])


if __name__ == "__main__":
    main()

