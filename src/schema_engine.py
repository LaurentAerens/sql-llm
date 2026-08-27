import re
import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any
from dataclasses import dataclass, field, asdict

from tokenizer import SymbolTable

@dataclass
class ColumnSchema:
    name: str
    data_type: str = "TEXT"
    is_pk: bool = False
    is_nullable: bool = True

@dataclass
class ForeignKeySchema:
    from_table: str
    from_column: str
    to_table: str
    to_column: str

@dataclass
class TableSchema:
    name: str
    columns: List[ColumnSchema] = field(default_factory=list)
    primary_keys: List[str] = field(default_factory=list)

    def get_column(self, col_name: str) -> Optional[ColumnSchema]:
        for col in self.columns:
            if col.name.lower() == col_name.lower():
                return col
        return None

@dataclass
class DBSchema:
    name: str = "default"
    tables: Dict[str, TableSchema] = field(default_factory=dict)
    foreign_keys: List[ForeignKeySchema] = field(default_factory=list)

    def add_table(self, table: TableSchema):
        self.tables[table.name.lower()] = table

    def get_table(self, table_name: str) -> Optional[TableSchema]:
        return self.tables.get(table_name.lower())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tables": {
                name: {
                    "name": tbl.name,
                    "columns": [asdict(c) for c in tbl.columns],
                    "primary_keys": tbl.primary_keys,
                }
                for name, tbl in self.tables.items()
            },
            "foreign_keys": [asdict(fk) for fk in self.foreign_keys],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DBSchema":
        schema = cls(name=data.get("name", "default"))
        for tbl_name, tbl_data in data.get("tables", {}).items():
            cols = [
                ColumnSchema(
                    name=c["name"],
                    data_type=c.get("data_type", "TEXT"),
                    is_pk=c.get("is_pk", False),
                    is_nullable=c.get("is_nullable", True),
                )
                for c in tbl_data.get("columns", [])
            ]
            table = TableSchema(
                name=tbl_data.get("name", tbl_name),
                columns=cols,
                primary_keys=tbl_data.get("primary_keys", []),
            )
            schema.add_table(table)

        for fk in data.get("foreign_keys", []):
            schema.foreign_keys.append(
                ForeignKeySchema(
                    from_table=fk["from_table"],
                    from_column=fk["from_column"],
                    to_table=fk["to_table"],
                    to_column=fk["to_column"],
                )
            )
        return schema

    def save_json(self, filepath: Union[str, Path]):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, filepath: Union[str, Path]) -> "DBSchema":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_sqlite(cls, db_path: Union[str, Path]) -> "DBSchema":
        """Introspects a live SQLite database file."""
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        schema = cls(name=Path(db_path).stem)

        # 1. Fetch tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [row[0] for row in cursor.fetchall()]

        for tbl_name in tables:
            # 2. Fetch columns
            cursor.execute(f"PRAGMA table_info('{tbl_name}');")
            # columns: cid, name, type, notnull, dflt_value, pk
            cols_info = cursor.fetchall()
            cols: List[ColumnSchema] = []
            pks: List[str] = []

            for col in cols_info:
                c_name = col[1]
                c_type = col[2] or "TEXT"
                is_notnull = bool(col[3])
                is_pk = bool(col[5])
                if is_pk:
                    pks.append(c_name)
                cols.append(
                    ColumnSchema(
                        name=c_name,
                        data_type=c_type,
                        is_pk=is_pk,
                        is_nullable=not is_notnull,
                    )
                )

            schema.add_table(TableSchema(name=tbl_name, columns=cols, primary_keys=pks))

            # 3. Fetch foreign keys
            cursor.execute(f"PRAGMA foreign_key_list('{tbl_name}');")
            # fk: id, seq, table, from, to, on_update, on_delete, match
            fk_info = cursor.fetchall()
            for fk in fk_info:
                to_tbl = fk[2]
                from_col = fk[3]
                to_col = fk[4]
                if from_col and to_col:
                    schema.foreign_keys.append(
                        ForeignKeySchema(
                            from_table=tbl_name,
                            from_column=from_col,
                            to_table=to_tbl,
                            to_column=to_col,
                        )
                    )

        conn.close()
        return schema

    @classmethod
    def from_ddl(cls, ddl_sql: str, schema_name: str = "ddl_schema") -> "DBSchema":
        """Parses standard CREATE TABLE DDL statements into a DBSchema."""
        schema = cls(name=schema_name)
        # Matches CREATE TABLE [IF NOT EXISTS] name ( ... )
        tbl_regex = re.compile(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_]+)\s*\((.*?)\);",
            re.IGNORECASE | re.DOTALL,
        )

        for match in tbl_regex.finditer(ddl_sql):
            tbl_name = match.group(1)
            body = match.group(2)
            cols: List[ColumnSchema] = []
            pks: List[str] = []

            # Split column / constraint lines
            lines = [l.strip() for l in body.split(",") if l.strip()]
            for line in lines:
                line_clean = " ".join(line.split())
                upper_line = line_clean.upper()

                # Table-level FOREIGN KEY (col) REFERENCES other_table(other_col)
                fk_match = re.search(
                    r"FOREIGN\s+KEY\s*\(([a-zA-Z0-9_]+)\)\s+REFERENCES\s+([a-zA-Z0-9_]+)\s*\(([a-zA-Z0-9_]+)\)",
                    line_clean,
                    re.IGNORECASE,
                )
                if fk_match:
                    from_col, to_tbl, to_col = fk_match.groups()
                    schema.foreign_keys.append(
                        ForeignKeySchema(
                            from_table=tbl_name,
                            from_column=from_col,
                            to_table=to_tbl,
                            to_column=to_col,
                        )
                    )
                    continue

                # Table-level PRIMARY KEY (col1, col2)
                pk_match = re.search(r"PRIMARY\s+KEY\s*\((.*?)\)", line_clean, re.IGNORECASE)
                if pk_match:
                    pk_cols = [c.strip() for c in pk_match.group(1).split(",")]
                    pks.extend(pk_cols)
                    continue

                # Column definition: name TYPE [CONSTRAINTS]
                parts = line_clean.split()
                if len(parts) >= 2:
                    c_name = parts[0]
                    c_type = parts[1].upper()
                    is_pk = "PRIMARY" in upper_line and "KEY" in upper_line
                    is_nullable = "NOT NULL" not in upper_line
                    if is_pk:
                        pks.append(c_name)

                    # Inline REFERENCES other(col)
                    ref_match = re.search(r"REFERENCES\s+([a-zA-Z0-9_]+)\s*\(([a-zA-Z0-9_]+)\)", line_clean, re.IGNORECASE)
                    if ref_match:
                        to_tbl, to_col = ref_match.groups()
                        schema.foreign_keys.append(
                            ForeignKeySchema(
                                from_table=tbl_name,
                                from_column=c_name,
                                to_table=to_tbl,
                                to_column=to_col,
                            )
                        )

                    cols.append(
                        ColumnSchema(
                            name=c_name,
                            data_type=c_type,
                            is_pk=is_pk,
                            is_nullable=is_nullable,
                        )
                    )

            schema.add_table(TableSchema(name=tbl_name, columns=cols, primary_keys=pks))
        return schema

    def to_canonical_tokens(self) -> Tuple[str, SymbolTable]:
        """
        Converts the schema structure into canonical slot sequence:
        [SCHEMA] <T1>(<T1_C1>, <T1_C2>) <T2>(<T2_C1>, <T2_C2>) [FK] <T2_C2> -> <T1_C1> [/SCHEMA]
        """
        sym_tab = SymbolTable()
        schema_tokens = ["[SCHEMA]"]

        # Register tables and their columns in order
        for tbl_name, tbl in self.tables.items():
            t_slot = sym_tab.get_or_create_table_slot(tbl.name)
            col_slots = []
            for col in tbl.columns:
                c_slot = sym_tab.get_or_create_col_slot(col.name, table_or_alias=tbl.name)
                col_slots.append(c_slot)
            schema_tokens.append(f"{t_slot}({', '.join(col_slots)})")

        # Encode Foreign Keys
        if self.foreign_keys:
            schema_tokens.append("[FK]")
            for fk in self.foreign_keys:
                from_col_slot = sym_tab.get_or_create_col_slot(fk.from_column, table_or_alias=fk.from_table)
                to_col_slot = sym_tab.get_or_create_col_slot(fk.to_column, table_or_alias=fk.to_table)
                schema_tokens.append(f"{from_col_slot} -> {to_col_slot}")

        schema_tokens.append("[/SCHEMA]\n")
        return " ".join(schema_tokens), sym_tab

    def to_schema_string(self) -> str:
        """Returns the canonical [SCHEMA] ... [/SCHEMA] string representation."""
        s, _ = self.to_canonical_tokens()
        return s


if __name__ == "__main__":
    ddl_example = """
    CREATE TABLE users (
        id INTEGER PRIMARY KEY,
        email TEXT NOT NULL,
        status TEXT
    );

    CREATE TABLE orders (
        order_id INTEGER PRIMARY KEY,
        user_id INTEGER REFERENCES users(id),
        total_amount REAL
    );
    """

    schema = DBSchema.from_ddl(ddl_example, "test_shop")
    print(f"Parsed Schema: {schema.name} with {len(schema.tables)} tables.")
    print("Tables:", list(schema.tables.keys()))
    print("Foreign Keys:", schema.foreign_keys)

    canonical_repr, sym_tab = schema.to_canonical_tokens()
    print("\n--- Canonical Schema Representation ---")
    print(canonical_repr)

