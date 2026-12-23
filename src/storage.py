"""
SQLite Persistence Layer for Fodre: Scan History & Daily Nutrition Meal Log.
"""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "fodre.db"


class FodreStorage:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scanned_at TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    is_uncertain INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meal_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_date TEXT NOT NULL,
                    logged_at TEXT NOT NULL,
                    meal_type TEXT NOT NULL,
                    food_label TEXT NOT NULL,
                    food_name_vi TEXT NOT NULL,
                    servings REAL NOT NULL,
                    calories REAL NOT NULL,
                    carbs_g REAL NOT NULL,
                    protein_g REAL NOT NULL,
                    fat_g REAL NOT NULL,
                    sugar_g REAL NOT NULL,
                    sodium_mg REAL NOT NULL
                )
                """
            )

    def add_scan(
        self,
        source_name: str,
        model_name: str,
        predicted_label: str,
        confidence: float,
        latency_ms: float,
        is_uncertain: bool,
    ) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scan_history
                (scanned_at, source_name, model_name, predicted_label, confidence, latency_ms, is_uncertain)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now, source_name, model_name, predicted_label, confidence, latency_ms, int(is_uncertain)),
            )

    def get_scans(self, limit: int = 50) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scan_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_scans(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM scan_history")

    def add_meal_log(
        self,
        meal_type: str,
        food_label: str,
        food_name_vi: str,
        servings: float,
        nutrition_per_serving: Dict[str, float],
        log_date: Optional[str] = None,
    ) -> None:
        d = log_date or date.today().isoformat()
        now = datetime.now().strftime("%H:%M")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meal_logs
                (log_date, logged_at, meal_type, food_label, food_name_vi, servings,
                 calories, carbs_g, protein_g, fat_g, sugar_g, sodium_mg)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    d,
                    now,
                    meal_type,
                    food_label,
                    food_name_vi,
                    round(servings, 2),
                    round(nutrition_per_serving["calories_kcal"] * servings, 1),
                    round(nutrition_per_serving["carbs_g"] * servings, 1),
                    round(nutrition_per_serving["protein_g"] * servings, 1),
                    round(nutrition_per_serving["fat_g"] * servings, 1),
                    round(nutrition_per_serving["sugar_g"] * servings, 1),
                    round(nutrition_per_serving["sodium_mg"] * servings, 1),
                ),
            )

    def get_meal_logs(self, log_date: Optional[str] = None) -> List[Dict]:
        d = log_date or date.today().isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM meal_logs WHERE log_date = ? ORDER BY id DESC", (d,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_meal_log(self, log_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM meal_logs WHERE id = ?", (log_id,))

    def get_daily_totals(self, log_date: Optional[str] = None) -> Dict[str, float]:
        logs = self.get_meal_logs(log_date)
        return {
            "calories": round(sum(r["calories"] for r in logs), 1),
            "carbs_g": round(sum(r["carbs_g"] for r in logs), 1),
            "protein_g": round(sum(r["protein_g"] for r in logs), 1),
            "fat_g": round(sum(r["fat_g"] for r in logs), 1),
            "sugar_g": round(sum(r["sugar_g"] for r in logs), 1),
            "sodium_mg": round(sum(r["sodium_mg"] for r in logs), 1),
            "meals_count": len(logs),
        }
