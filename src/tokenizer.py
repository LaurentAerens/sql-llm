import re
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any, Set
from dataclasses import dataclass, field

@dataclass
class TokenInfo:
    id: int
    text: str
    paren_delta: int = 0
    case_delta: int = 0

@dataclass
class SymbolTable:
    """Stores the bidirectional mapping between concrete SQL identifiers and canonical slot tokens."""
    table_to_slot: Dict[str, str] = field(default_factory=dict)       # lowercase table -> <T1>
    slot_to_table: Dict[str, str] = field(default_factory=dict)       # <T1> -> original table
    alias_to_slot: Dict[str, str] = field(default_factory=dict)       # lowercase alias -> <A1>
    slot_to_alias: Dict[str, str] = field(default_factory=dict)       # <A1> -> original alias
    alias_to_table_slot: Dict[str, str] = field(default_factory=dict) # <A1> -> <T1>
    col_to_slot: Dict[Tuple[str, str], str] = field(default_factory=dict) # (owner_slot, lowercase_col) -> <T1_C1>
    slot_to_col: Dict[str, str] = field(default_factory=dict)         # <T1_C1> -> original col name
    cte_to_slot: Dict[str, str] = field(default_factory=dict)         # lowercase cte -> <CTE1>
    slot_to_cte: Dict[str, str] = field(default_factory=dict)         # <CTE1> -> original cte name

    # Counters for allocating new slots
    next_table_idx: int = 1
    next_alias_idx: int = 1
    next_cte_idx: int = 1
    table_col_counters: Dict[str, int] = field(default_factory=dict)
    standalone_col_counter: int = 1

    def get_or_create_table_slot(self, table_name: str) -> str:
        key = table_name.lower()
        if key in self.table_to_slot:
            return self.table_to_slot[key]
        slot = f"<T{self.next_table_idx}>"
        self.next_table_idx += 1
        self.table_to_slot[key] = slot
        self.slot_to_table[slot] = table_name
        return slot

    def get_or_create_cte_slot(self, cte_name: str) -> str:
        key = cte_name.lower()
        if key in self.cte_to_slot:
            return self.cte_to_slot[key]
        slot = f"<CTE{self.next_cte_idx}>"
        self.next_cte_idx += 1
        self.cte_to_slot[key] = slot
        self.slot_to_cte[slot] = cte_name
        return slot

    def get_or_create_alias_slot(self, alias_name: str, table_slot: Optional[str] = None) -> str:
        key = alias_name.lower()
        if key in self.alias_to_slot:
            slot = self.alias_to_slot[key]
            if table_slot and slot not in self.alias_to_table_slot:
                self.alias_to_table_slot[slot] = table_slot
            return slot
        slot = f"<A{self.next_alias_idx}>"
        self.next_alias_idx += 1
        self.alias_to_slot[key] = slot
        self.slot_to_alias[slot] = alias_name
        if table_slot:
            self.alias_to_table_slot[slot] = table_slot
        return slot

    def get_or_create_col_slot(self, col_name: str, table_or_alias: Optional[str] = None) -> str:
        col_key = col_name.lower()
        owner_slot = None
        if table_or_alias:
            owner_key = table_or_alias.lower()
            if owner_key in self.alias_to_slot:
                alias_slot = self.alias_to_slot[owner_key]
                owner_slot = self.alias_to_table_slot.get(alias_slot, alias_slot)
            elif owner_key in self.table_to_slot:
                owner_slot = self.table_to_slot[owner_key]
            elif owner_key in self.cte_to_slot:
                owner_slot = self.cte_to_slot[owner_key]
            elif table_or_alias.startswith("<T") or table_or_alias.startswith("<A") or table_or_alias.startswith("<CTE"):
                if table_or_alias in self.alias_to_table_slot:
                    owner_slot = self.alias_to_table_slot[table_or_alias]
                else:
                    owner_slot = table_or_alias

        lookup_key = (owner_slot or "", col_key)
        if lookup_key in self.col_to_slot:
            return self.col_to_slot[lookup_key]

        if owner_slot and owner_slot.startswith("<T"):
            t_num = owner_slot.strip("<>T")
            c_idx = self.table_col_counters.get(owner_slot, 1)
            self.table_col_counters[owner_slot] = c_idx + 1
            slot = f"<T{t_num}_C{c_idx}>"
        elif owner_slot and owner_slot.startswith("<CTE"):
            c_num = owner_slot.strip("<>CTE")
            c_idx = self.table_col_counters.get(owner_slot, 1)
            self.table_col_counters[owner_slot] = c_idx + 1
            slot = f"<CTE{c_num}_C{c_idx}>"
        elif owner_slot and owner_slot.startswith("<A"):
            a_num = owner_slot.strip("<>A")
            c_idx = self.table_col_counters.get(owner_slot, 1)
            self.table_col_counters[owner_slot] = c_idx + 1
            slot = f"<T{a_num}_C{c_idx}>"
        else:
            # Standalone or if only 1 table exists, attribute to <T1>
            if self.next_table_idx == 2 and "<T1>" in self.slot_to_table:
                c_idx = self.table_col_counters.get("<T1>", 1)
                self.table_col_counters["<T1>"] = c_idx + 1
                slot = f"<T1_C{c_idx}>"
            else:
                slot = f"<C{self.standalone_col_counter}>"
                self.standalone_col_counter += 1

        self.col_to_slot[lookup_key] = slot
        self.slot_to_col[slot] = col_name
        return slot


class SQLTokenizer:
    """
    Tokenizer for SQL with bidirectional identifier canonicalization and depth tracking.
    Uses ~220 tokens covering SQL standard keywords, functions, operators, and canonical slots.
    """

    SPECIAL_TOKENS = [
        "<pad>", "<bos>", "<eos>", "<unk>",
        "[SCHEMA]", "[/SCHEMA]", "[FK]", "->"
    ]

    CANONICAL_SLOT_TOKENS = (
        # Tables (<T1> to <T8>)
        [f"<T{i}>" for i in range(1, 9)] +
        # CTEs (<CTE1> to <CTE4>)
        [f"<CTE{i}>" for i in range(1, 5)] +
        # Aliases (<A1> to <A8>)
        [f"<A{i}>" for i in range(1, 9)] +
        # Table Columns (<T1_C1> to <T8_C8>)
        [f"<T{t}_C{c}>" for t in range(1, 9) for c in range(1, 9)] +
        # CTE Columns (<CTE1_C1> to <CTE4_C4>)
        [f"<CTE{t}_C{c}>" for t in range(1, 5) for c in range(1, 5)] +
        # Standalone Columns (<C1> to <C8>)
        [f"<C{i}>" for i in range(1, 9)] +
        # Literal / Value placeholders
        ["<VAL_INT>", "<VAL_STR>", "<VAL_FLOAT>", "<VAL_DATE>", "<VAL_NULL>", "<VAL_PARAM>"]
    )

    SQL_KEYWORDS = [
        "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS",
        "ON", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET",
        "WITH", "AS", "UNION", "ALL", "INTERSECT", "EXCEPT", "DISTINCT",
        "AND", "OR", "NOT", "IN", "LIKE", "ILIKE", "IS", "NULL", "BETWEEN", "EXISTS",
        "CASE", "WHEN", "THEN", "ELSE", "END",
        "COUNT", "SUM", "AVG", "MIN", "MAX", "COALESCE", "OVER", "PARTITION",
        "ROW_NUMBER", "RANK", "DENSE_RANK", "LAG", "LEAD", "FIRST_VALUE", "LAST_VALUE",
        "CAST", "CONCAT", "SUBSTRING", "EXTRACT", "NOW", "CURRENT_TIMESTAMP",
        "CREATE", "TABLE", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE",
        "PRIMARY", "KEY", "FOREIGN", "REFERENCES", "INT", "INTEGER", "VARCHAR", "TEXT", "BOOLEAN"
    ]

    OPERATORS_AND_DELIMITERS = [
        "(", ")", ",", ".", ";", "*", "+", "-", "/", "%",
        "=", "!=", "<>", "<", ">", "<=", ">=", "::"
    ]

    WHITESPACE_TOKENS = ["\n", " ", "  ", "    ", "\t"]

    def __init__(self):
        seen = set()
        self.vocab: List[str] = []

        all_elements = (
            self.SPECIAL_TOKENS +
            self.CANONICAL_SLOT_TOKENS +
            self.SQL_KEYWORDS +
            self.OPERATORS_AND_DELIMITERS +
            self.WHITESPACE_TOKENS
        )

        for tok in all_elements:
            if tok not in seen:
                seen.add(tok)
                self.vocab.append(tok)

        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'\":#@$!?-+*/<>=[]{}()":
            if ch not in seen:
                seen.add(ch)
                self.vocab.append(ch)

        self.char_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.id_to_char = {idx: tok for idx, tok in enumerate(self.vocab)}

        self.pad_id = self.char_to_id["<pad>"]
        self.bos_id = self.char_to_id["<bos>"]
        self.eos_id = self.char_to_id["<eos>"]
        self.unk_id = self.char_to_id["<unk>"]

        self._build_token_deltas()

    def _build_token_deltas(self):
        self.tokens_info: List[TokenInfo] = []
        self.paren_deltas: List[int] = []
        self.case_deltas: List[int] = []

        for idx, token_str in enumerate(self.vocab):
            p_delta = 0
            c_delta = 0
            if token_str == "(":
                p_delta = 1
            elif token_str == ")":
                p_delta = -1
            elif token_str.upper() == "CASE":
                c_delta = 1
            elif token_str.upper() == "END":
                c_delta = -1

            info = TokenInfo(id=idx, text=token_str, paren_delta=p_delta, case_delta=c_delta)
            self.tokens_info.append(info)
            self.paren_deltas.append(p_delta)
            self.case_deltas.append(c_delta)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_token_info(self, token_id: int) -> TokenInfo:
        if 0 <= token_id < len(self.tokens_info):
            return self.tokens_info[token_id]
        return TokenInfo(id=token_id, text="", paren_delta=0, case_delta=0)

    def compute_depth_sequences(self, token_ids: List[int], max_depth: int = 32) -> List[int]:
        """Calculates running composite structural depth (parentheses + CASE..END blocks)."""
        depths = []
        current_depth = 0
        for tid in token_ids:
            clamped = min(max(0, current_depth), max_depth - 1)
            depths.append(clamped)
            info = self.get_token_info(tid)
            current_depth = max(0, current_depth + info.paren_delta + info.case_delta)
        return depths

    def is_balanced(self, code: str) -> bool:
        """
        Validates whether parentheses `()` and `CASE ... END` blocks in the SQL code
        are fully balanced without underflow or mismatch.
        """
        stack: List[str] = []
        # Tokenize roughly for parens and CASE/END words
        words_and_parens = re.findall(r"\(|\)|\bCASE\b|\bEND\b", code, flags=re.IGNORECASE)
        for tok in words_and_parens:
            tok_upper = tok.upper()
            if tok == "(":
                stack.append("(")
            elif tok == ")":
                if not stack or stack[-1] != "(":
                    return False
                stack.pop()
            elif tok_upper == "CASE":
                stack.append("CASE")
            elif tok_upper == "END":
                if not stack or stack[-1] != "CASE":
                    return False
                stack.pop()
        return len(stack) == 0

    def get_unclosed_delimiters(self, code: str) -> List[str]:
        """Returns stack of unclosed opening delimiters ('(' or 'CASE')."""
        stack: List[str] = []
        words_and_parens = re.findall(r"\(|\)|\bCASE\b|\bEND\b", code, flags=re.IGNORECASE)
        for tok in words_and_parens:
            tok_upper = tok.upper()
            if tok == "(":
                stack.append("(")
            elif tok == ")":
                if stack and stack[-1] == "(":
                    stack.pop()
            elif tok_upper == "CASE":
                stack.append("CASE")
            elif tok_upper == "END":
                if stack and stack[-1] == "CASE":
                    stack.pop()
        return stack

    # -------------------------------------------------------------------------
    # Canonicalization & De-canonicalization Pipeline
    # -------------------------------------------------------------------------


    def canonicalize(
        self,
        raw_sql: str,
        known_schema: Optional[Any] = None,
        symbol_table: Optional[SymbolTable] = None
    ) -> Tuple[str, SymbolTable]:
        """
        Converts raw SQL into canonical slot notation (<T1>, <A1>, <T1_C1>, <VAL_STR>, etc.).
        Maintains consistency via SymbolTable.
        """
        if symbol_table is None:
            symbol_table = SymbolTable()

        # If known schema is provided, register all its tables and columns first
        if known_schema:
            tables = getattr(known_schema, "tables", {})
            for tbl_name, tbl_obj in tables.items():
                t_slot = symbol_table.get_or_create_table_slot(tbl_name)
                cols = getattr(tbl_obj, "columns", [])
                for col in cols:
                    c_name = getattr(col, "name", str(col))
                    symbol_table.get_or_create_col_slot(c_name, table_or_alias=tbl_name)

        pattern = re.compile(
            r"(?P<STRING>'[^']*'|\"[^\"]*\")|"
            r"(?P<NUMBER>\b\d+\.?\d*\b)|"
            r"(?P<OPERATOR>::|!=|<>|<=|>=|[=<>+*/%-])|"
            r"(?P<PUNCT>[\(\),.;])|"
            r"(?P<IDENT>[a-zA-Z_][a-zA-Z0-9_]*)|"
            r"(?P<SPACE>\s+)|"
            r"(?P<OTHER>.)"
        )

        tokens = []
        for match in pattern.finditer(raw_sql):
            tokens.append((match.lastgroup, match.group()))

        n = len(tokens)
        kw_set = {k.upper() for k in self.SQL_KEYWORDS}

        # Pass 1: Discover Table Names, CTEs, and Aliases across entire query
        i = 0
        while i < n:
            kind, text = tokens[i]
            upper = text.upper()

            # Detect CTE definitions: WITH cte_name AS (
            if upper == "WITH":
                j = i + 1
                while j < n and tokens[j][0] == "SPACE":
                    j += 1
                if j < n and tokens[j][0] == "IDENT" and tokens[j][1].upper() not in kw_set:
                    cte_name = tokens[j][1]
                    symbol_table.get_or_create_cte_slot(cte_name)

            # Detect FROM / JOIN table declarations: FROM table_name [AS] alias_name
            if upper in ("FROM", "JOIN", "INTO", "UPDATE", "TABLE"):
                j = i + 1
                while j < n and tokens[j][0] == "SPACE":
                    j += 1
                if j < n and tokens[j][0] == "IDENT" and tokens[j][1].upper() not in kw_set:
                    tbl_name = tokens[j][1]
                    t_slot = symbol_table.get_or_create_table_slot(tbl_name)
                    # Check for alias: table_name alias OR table_name AS alias
                    k = j + 1
                    while k < n and tokens[k][0] == "SPACE":
                        k += 1
                    if k < n and tokens[k][1].upper() == "AS":
                        k += 1
                        while k < n and tokens[k][0] == "SPACE":
                            k += 1
                    if k < n and tokens[k][0] == "IDENT" and tokens[k][1].upper() not in kw_set:
                        alias_name = tokens[k][1]
                        symbol_table.get_or_create_alias_slot(alias_name, table_slot=t_slot)
            i += 1

        # Pass 2: Rewrite tokens to canonical representation
        out_tokens = []
        i = 0
        while i < n:
            kind, text = tokens[i]
            upper = text.upper()
            lower = text.lower()

            if kind == "SPACE":
                out_tokens.append(text)
                i += 1
                continue

            if kind == "STRING":
                out_tokens.append("<VAL_STR>")
                i += 1
                continue

            if kind == "NUMBER":
                if "." in text:
                    out_tokens.append("<VAL_FLOAT>")
                else:
                    out_tokens.append("<VAL_INT>")
                i += 1
                continue

            # Check for table.column or alias.column (e.g. u.id or users.id)
            if kind == "IDENT" and i + 2 < n and tokens[i+1][1] == "." and tokens[i+2][0] == "IDENT":
                prefix_ident = text
                col_ident = tokens[i+2][1]
                prefix_lower = prefix_ident.lower()

                if prefix_lower in symbol_table.alias_to_slot:
                    a_slot = symbol_table.alias_to_slot[prefix_lower]
                    c_slot = symbol_table.get_or_create_col_slot(col_ident, table_or_alias=prefix_ident)
                    out_tokens.append(f"{a_slot}.{c_slot}")
                    i += 3
                    continue
                elif prefix_lower in symbol_table.table_to_slot:
                    t_slot = symbol_table.table_to_slot[prefix_lower]
                    c_slot = symbol_table.get_or_create_col_slot(col_ident, table_or_alias=prefix_ident)
                    out_tokens.append(f"{t_slot}.{c_slot}")
                    i += 3
                    continue
                elif prefix_lower in symbol_table.cte_to_slot:
                    cte_slot = symbol_table.cte_to_slot[prefix_lower]
                    c_slot = symbol_table.get_or_create_col_slot(col_ident, table_or_alias=prefix_ident)
                    out_tokens.append(f"{cte_slot}.{c_slot}")
                    i += 3
                    continue

            if kind == "IDENT":
                if upper in kw_set:
                    out_tokens.append(upper)
                elif lower in symbol_table.table_to_slot:
                    out_tokens.append(symbol_table.table_to_slot[lower])
                elif lower in symbol_table.cte_to_slot:
                    out_tokens.append(symbol_table.cte_to_slot[lower])
                elif lower in symbol_table.alias_to_slot:
                    out_tokens.append(symbol_table.alias_to_slot[lower])
                else:
                    # Unprefixed Column identifier
                    c_slot = symbol_table.get_or_create_col_slot(text)
                    out_tokens.append(c_slot)
                i += 1
                continue

            out_tokens.append(text)
            i += 1

        canonical_sql = "".join(out_tokens)
        return canonical_sql, symbol_table

    def decanonicalize(
        self,
        canonical_sql: str,
        symbol_table: SymbolTable,
        known_schema: Optional[Any] = None
    ) -> str:
        """
        Translates canonical SQL tokens back into original concrete identifier names.
        Handles novel/unseen slots by querying schema or generating fallback names.
        """
        slot_pattern = re.compile(r"<[A-Z0-9_]+>")

        def replace_slot(match: re.Match) -> str:
            slot = match.group()

            # Tables
            if slot in symbol_table.slot_to_table:
                return symbol_table.slot_to_table[slot]
            # Aliases
            if slot in symbol_table.slot_to_alias:
                return symbol_table.slot_to_alias[slot]
            # CTEs
            if slot in symbol_table.slot_to_cte:
                return symbol_table.slot_to_cte[slot]
            # Columns
            if slot in symbol_table.slot_to_col:
                return symbol_table.slot_to_col[slot]

            # Literal placeholders
            if slot == "<VAL_INT>":
                return "1"
            if slot == "<VAL_FLOAT>":
                return "1.0"
            if slot == "<VAL_STR>":
                return "'value'"
            if slot == "<VAL_DATE>":
                return "'2026-01-01'"
            if slot == "<VAL_NULL>":
                return "NULL"
            if slot == "<VAL_PARAM>":
                return "?"

            # Handling novel / unseen slots generated by the SLM
            if slot.startswith("<T") and "_C" in slot:
                parts = slot.strip("<>").split("_C")
                t_slot = f"<{parts[0]}>"
                c_idx = int(parts[1])
                if known_schema and t_slot in symbol_table.slot_to_table:
                    tbl_name = symbol_table.slot_to_table[t_slot]
                    tables = getattr(known_schema, "tables", {})
                    if tbl_name in tables:
                        cols = getattr(tables[tbl_name], "columns", [])
                        if 1 <= c_idx <= len(cols):
                            col_obj = cols[c_idx - 1]
                            return getattr(col_obj, "name", str(col_obj))
                return f"col_{parts[1]}"

            if slot.startswith("<T") and slot.strip("<>")[1:].isdigit():
                t_num = slot.strip("<>")[1:]
                return f"table_{t_num}"

            if slot.startswith("<A") and slot.strip("<>")[1:].isdigit():
                a_num = slot.strip("<>")[1:]
                return f"t{a_num}"

            if slot.startswith("<C") and slot.strip("<>")[1:].isdigit():
                c_num = slot.strip("<>")[1:]
                return f"col_{c_num}"

            return slot

        return slot_pattern.sub(replace_slot, canonical_sql)

    # -------------------------------------------------------------------------
    # Token Encoding & Decoding
    # -------------------------------------------------------------------------

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Encodes canonical SQL string into Token IDs."""
        tokens: List[int] = []
        if add_special_tokens:
            tokens.append(self.bos_id)

        token_regex = re.compile(
            r"\[SCHEMA\]|\[/SCHEMA\]|\[FK\]|->|"
            r"<[A-Z0-9_]+>|"
            r"[A-Z_]+|"
            r"::|!=|<>|<=|>=|[=<>+*/%-,.;()]|"
            r"\n| {4}| {2}| |\t|"
            r"."
        )

        for match in token_regex.finditer(text):
            tok = match.group()
            if tok in self.char_to_id:
                tokens.append(self.char_to_id[tok])
            else:
                for ch in tok:
                    tokens.append(self.char_to_id.get(ch, self.unk_id))

        if add_special_tokens:
            tokens.append(self.eos_id)
        return tokens

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decodes Token IDs back into string."""
        pieces = []
        special_ids = {self.pad_id, self.bos_id, self.eos_id, self.unk_id} if skip_special_tokens else set()

        for tid in token_ids:
            if tid in special_ids:
                continue
            if 0 <= tid < len(self.vocab):
                pieces.append(self.id_to_char[tid])
        return "".join(pieces)

    def save(self, filepath: Union[str, Path]):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        tokens_info_list = [
            {
                "id": info.id,
                "text": info.text,
                "paren_delta": info.paren_delta,
                "case_delta": info.case_delta,
            }
            for info in self.tokens_info
        ]
        data = {
            "vocab": self.vocab,
            "paren_deltas": self.paren_deltas,
            "case_deltas": self.case_deltas,
            "tokens_info": tokens_info_list,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]):
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls()
        tokenizer.vocab = data.get("vocab", tokenizer.vocab)
        tokenizer.char_to_id = {tok: idx for idx, tok in enumerate(tokenizer.vocab)}
        tokenizer.id_to_char = {idx: tok for idx, tok in enumerate(tokenizer.vocab)}
        tokenizer._build_token_deltas()
        return tokenizer


if __name__ == "__main__":
    tokenizer = SQLTokenizer()
    print(f"SQL Tokenizer Initialized! Vocab Size: {tokenizer.vocab_size}")

    sample_sql = """SELECT u.id, u.email, COUNT(o.order_id)
FROM users u
JOIN orders o ON u.id = o.user_id
WHERE u.status = 'active' AND o.total > 100
GROUP BY u.id, u.email
ORDER BY u.id DESC;"""

    canonical_sql, sym_tab = tokenizer.canonicalize(sample_sql)
    print("\n--- Canonicalized SQL ---")
    print(canonical_sql)

    tokens = tokenizer.encode(canonical_sql)
    print(f"\nToken count: {len(tokens)}")

    restored_canonical = tokenizer.decode(tokens)
    restored_sql = tokenizer.decanonicalize(restored_canonical, sym_tab)
    print("\n--- Restored SQL ---")
    print(restored_sql)

