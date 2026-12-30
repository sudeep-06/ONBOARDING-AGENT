"""Unit tests for Batch 2: storage adapters, Java/Go/Rust/C++ parsing, and call graphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.analysis.call_graph import build_call_graph_edges
from app.analysis.multilang_parser import (
    parse_cpp_source,
    parse_extended_language,
    parse_go_source,
    parse_java_source,
    parse_rust_source,
)
from app.core.exceptions import SecurityError
from app.db.object_storage import LocalObjectStorage, S3ObjectStorage
from app.schemas.models import SymbolRecord


def test_local_object_storage_roundtrip_and_traversal_guard(tmp_path: Path) -> None:
    storage = LocalObjectStorage(tmp_path / "artifacts")
    storage.put_bytes("repo1/docs.zip", b"PK\x03\x04demo")
    assert storage.get_bytes("repo1/docs.zip") == b"PK\x03\x04demo"
    assert storage.get_bytes("repo1/missing.zip") is None

    with pytest.raises(SecurityError):
        storage.put_bytes("../escape.txt", b"nope")

    storage.delete("repo1/docs.zip")
    assert storage.get_bytes("repo1/docs.zip") is None


def test_s3_object_storage_with_fake_client() -> None:
    class _FakeBody:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

    class _FakeS3:
        def __init__(self) -> None:
            self.store: dict[str, bytes] = {}

        def put_object(self, **kwargs: Any) -> None:
            self.store[kwargs["Key"]] = kwargs["Body"]

        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs["Key"] not in self.store:
                raise KeyError("missing")
            return {"Body": _FakeBody(self.store[kwargs["Key"]])}

        def delete_object(self, **kwargs: Any) -> None:
            self.store.pop(kwargs["Key"], None)

    storage = S3ObjectStorage(bucket="repomind-test", client=_FakeS3())
    uri = storage.put_bytes("exports/a.zip", b"hello")
    assert uri == "s3://repomind-test/exports/a.zip"
    assert storage.get_bytes("exports/a.zip") == b"hello"
    storage.delete("exports/a.zip")
    assert storage.get_bytes("exports/a.zip") is None


def test_postgres_migration_file_exists() -> None:
    sql_path = Path("app/db/migrations/001_postgres_pgvector.sql")
    assert sql_path.exists()
    content = sql_path.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in content
    assert "code_embeddings" in content


def test_multilang_parsers_java_go_rust_cpp() -> None:
    java = """
import java.util.List;
public class OrderService {
    public static void main(String[] args) {
        System.out.println("ok");
    }
}
"""
    jr = parse_java_source("OrderService.java", java)
    assert jr.is_entry_point is True
    assert "java.util.List" in jr.imports
    assert any(s.name == "OrderService" for s in jr.symbols)

    go = """
package main
import (
    "fmt"
    "net/http"
)
type Server struct{}
func main() {
    fmt.Println(http.StatusOK)
}
"""
    gr = parse_go_source("main.go", go)
    assert gr.is_entry_point is True
    assert {"fmt", "net/http"}.issubset(set(gr.imports))
    assert any(s.name == "Server" for s in gr.symbols)

    rust = """
use std::collections::HashMap;
pub struct Config { pub port: u16 }
pub async fn start_server() {}
fn main() {}
"""
    rr = parse_rust_source("src/main.rs", rust)
    assert rr.is_entry_point is True
    assert any(s.name == "Config" for s in rr.symbols)
    assert any(s.name == "start_server" and s.kind == "async_function" for s in rr.symbols)

    cpp = """
#include <iostream>
class Engine {};
int main() {
    return 0;
}
"""
    cr = parse_cpp_source("src/main.cpp", cpp)
    assert cr.is_entry_point is True
    assert "iostream" in cr.imports
    assert any(s.name == "Engine" for s in cr.symbols)

    assert parse_extended_language("README.md", "Markdown", "# hi") is None


def test_call_graph_builder_resolves_cross_file_calls() -> None:
    symbols = [
        SymbolRecord(
            file_path="app/math_utils.py",
            name="calculate_score",
            kind="function",
            start_line=1,
            end_line=2,
        ),
        SymbolRecord(
            file_path="app/api.py",
            name="endpoint",
            kind="function",
            start_line=1,
            end_line=3,
        ),
    ]
    contents = {
        "app/math_utils.py": "def calculate_score(x):\n    return x * 2\n",
        "app/api.py": "def endpoint():\n    return calculate_score(21)\n",
    }
    edges = build_call_graph_edges(symbols, contents)
    assert len(edges) == 1
    assert (edges[0].source, edges[0].target, edges[0].kind) == (
        "app/api.py",
        "app/math_utils.py",
        "call",
    )
    assert edges[0].import_name == "calculate_score()"
