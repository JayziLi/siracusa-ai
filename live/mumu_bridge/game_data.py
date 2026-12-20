"""Official act3autochess@V3_1_1 static catalogue, numeric identifier lookup, and focus plan table."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

GAME_DATA_DIR = Path(__file__).resolve().parents[1] / "v042/Stronghold-Protocol/data/versions/act3autochess-v3_1_1"


class Catalogue:
    """Mirrors botGarrisonRL.js catalogueOf() + numeric wire identifier maps."""

    def __init__(
        self,
        data_dir: Path = GAME_DATA_DIR,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.chess: dict[str, dict[str, Any]] = json.loads((self.data_dir / "chess.json").read_text(encoding="utf-8"))
        self.items: dict[str, dict[str, Any]] = json.loads((self.data_dir / "items.json").read_text(encoding="utf-8"))
        self.bonds: dict[str, dict[str, Any]] = json.loads((self.data_dir / "bonds.json").read_text(encoding="utf-8"))
        self.bands: dict[str, dict[str, Any]] = json.loads((self.data_dir / "bands.json").read_text(encoding="utf-8"))
        self.bosses: dict[str, dict[str, Any]] = json.loads((self.data_dir / "bosses.json").read_text(encoding="utf-8"))
        self.stages: dict[str, dict[str, Any]] = json.loads((self.data_dir / "stages.json").read_text(encoding="utf-8"))
        self.enemies: dict[str, dict[str, Any]] = json.loads((self.data_dir / "enemies.json").read_text(encoding="utf-8"))

        # Ordered indices matching policy_server.py / botGarrisonRL.js
        self.chess_base: list[dict[str, Any]] = sorted(
            (x for x in self.chess.values() if not x.get("isGolden")),
            key=lambda x: x["chessId"],
        )
        self.bond_ids: list[str] = list(self.bonds.keys())
        self.item_base: list[dict[str, Any]] = sorted(
            (x for x in self.items.values() if not x.get("isGolden")),
            key=lambda x: x["id"],
        )
        self.band_ids: list[str] = list(self.bands.keys())
        self.boss_ids: list[str] = list(self.bosses.keys())
        self.stage_ids: list[str] = list(self.stages.keys())

        self.op_idx: dict[str, int] = {x["chessId"]: i for i, x in enumerate(self.chess_base)}
        self.cov_idx: dict[str, int] = {b: i for i, b in enumerate(self.bond_ids)}
        self.item_idx: dict[str, int] = {x["id"]: i for i, x in enumerate(self.item_base)}

        # Numeric wire identifier maps (verified against live MuMu protocol packets)
        self.num_to_chess: dict[int, dict[str, Any]] = {}
        for rec in self.chess.values():
            ident = rec.get("identifier")
            if isinstance(ident, int):
                self.num_to_chess[ident] = rec

        self.num_to_item: dict[int, dict[str, Any]] = {}
        for rec in self.items.values():
            ident = rec.get("identifier")
            if isinstance(ident, int):
                self.num_to_item[ident] = rec

        self.num_to_bond: dict[int, dict[str, Any]] = {}
        for bid, rec in self.bonds.items():
            ident = rec.get("identifier")
            if isinstance(ident, int):
                self.num_to_bond[ident] = {"bondId": bid, **rec}

    def resolve_num(self, num_id: int) -> tuple[str, dict[str, Any] | None]:
        """Resolve a uint16 wire identifier to ('chess'|'item'|'unknown', record)."""
        if num_id in self.num_to_chess:
            return "chess", self.num_to_chess[num_id]
        if num_id in self.num_to_item:
            return "item", self.num_to_item[num_id]
        return "unknown", None

    def op_of(self, chess_id: str) -> int:
        rec = self.chess.get(chess_id)
        if not rec:
            return -1
        return self.op_idx.get(rec.get("baseId", chess_id), -1)

    def item_of(self, item_id: str) -> int:
        rec = self.items.get(item_id)
        if not rec:
            return -1
        return self.item_idx.get(rec.get("baseId", item_id), -1)

    def is_golden_chess(self, chess_id: str) -> bool:
        return bool(self.chess.get(chess_id, {}).get("isGolden", False))

    def base_chess_id(self, chess_id: str) -> str:
        return self.chess.get(chess_id, {}).get("baseId", chess_id)

    def chess_name(self, chess_id: str) -> str:
        rec = self.chess.get(chess_id)
        if not rec:
            return chess_id
        prefix = "精锐·" if rec.get("isGolden") else ""
        return f"{prefix}{rec.get('name', chess_id)}"

    def item_name(self, item_id: str) -> str:
        rec = self.items.get(item_id)
        if not rec:
            return item_id
        return rec.get("name", item_id)

    def bond_name(self, bond_id: str) -> str:
        return self.bonds.get(bond_id, {}).get("name", bond_id)

    def band_name(self, band_id: str) -> str:
        return self.bands.get(band_id, {}).get("name", band_id)

    def boss_name(self, boss_id: str) -> str:
        return self.bosses.get(boss_id, {}).get("name", boss_id)
