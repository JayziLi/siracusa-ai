"""Per-decision screenshot recorder, audit log, and expected-vs-actual state verifier.

Every match creates an isolated audit directory `runs\\<timestamp>\\`:
  - `trace.jsonl`: structured record of every decision (before/after screenshots, obs, model output,
    expected state diff, actual visual state diff, verified flag, and recovery/rollback action).
  - `rXX_sYY_<tag>_before.png` / `rXX_sYY_<tag>_after.png`: full-res 1920x1080 evidence frames.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")


class DecisionAuditor:
    """Records every model/formula/layout decision with before/after screenshots & strict verification."""

    def __init__(self, run_tag: Optional[str] = None, enabled: bool = True):
        self.enabled = enabled
        ts = time.strftime("%Y%m%d_%H%M%S")
        name = f"{ts}_{run_tag}" if run_tag else ts
        self.run_dir = os.path.join(RUNS_DIR, name)
        self.trace_path = os.path.join(self.run_dir, "trace.jsonl")
        self.report_path = os.path.join(self.run_dir, "report.md")
        self.seq = 0
        self.stats = {"total": 0, "verified": 0, "mismatches": 0, "rollbacks": 0}
        if self.enabled:
            os.makedirs(self.run_dir, exist_ok=True)
            self._init_report()

    def _init_report(self) -> None:
        try:
            with open(self.report_path, "w", encoding="utf-8") as f:
                f.write("# GarrisonLive 实机决策与摆位核对对比报告\n\n")
                f.write("| 步数 | 回合 | 阶段 | 模型/摆位输出（期望） | 实机红雪核对（实际） | 核对 | 动作 |\n")
                f.write("| :---: | :---: | :--- | :--- | :--- | :---: | :--- |\n")
        except Exception:
            pass

    def start_new_game(self, run_tag: Optional[str] = None) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        name = f"{ts}_{run_tag}" if run_tag else ts
        self.run_dir = os.path.join(RUNS_DIR, name)
        self.trace_path = os.path.join(self.run_dir, "trace.jsonl")
        self.report_path = os.path.join(self.run_dir, "report.md")
        self.seq = 0
        self.stats = {"total": 0, "verified": 0, "mismatches": 0, "rollbacks": 0}
        if self.enabled:
            os.makedirs(self.run_dir, exist_ok=True)
            self._init_report()
        return self.run_dir

    def _save_png(self, img: Optional[np.ndarray], filename: str) -> Optional[str]:
        if not self.enabled or img is None:
            return None
        path = os.path.join(self.run_dir, filename)
        try:
            cv2.imwrite(path, img)
            return filename
        except Exception:
            return None

    def record_step(
        self,
        *,
        rnd: int,
        phase: str,
        action_name: str,
        model_output: Dict[str, Any],
        expected: Dict[str, Any],
        actual: Dict[str, Any],
        verified: bool,
        mismatch: str = "",
        recovery: str = "none",
        before_img: Optional[np.ndarray] = None,
        after_img: Optional[np.ndarray] = None,
        obs_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.seq += 1
        self.stats["total"] += 1
        if verified:
            self.stats["verified"] += 1
        else:
            self.stats["mismatches"] += 1
        if recovery and recovery != "none":
            self.stats["rollbacks"] += 1

        safe_tag = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in phase)[:24]
        prefix = f"r{int(rnd):02d}_s{self.seq:03d}_{safe_tag}"
        b_rel = self._save_png(before_img, f"{prefix}_before.png")
        a_rel = self._save_png(after_img, f"{prefix}_after.png")

        entry = {
            "seq": self.seq,
            "t": round(time.time(), 3),
            "ts": time.strftime("%H:%M:%S"),
            "round": int(rnd),
            "phase": phase,
            "action": action_name,
            "model_output": model_output,
            "expected": expected,
            "actual": actual,
            "verified": bool(verified),
            "mismatch": mismatch,
            "recovery": recovery,
            "before_img": b_rel,
            "after_img": a_rel,
            "obs": obs_summary or {},
        }
        if self.enabled:
            try:
                with open(self.trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                mark = "✓" if verified else "✗"
                exp_s = json.dumps(expected, ensure_ascii=False)
                act_s = json.dumps(actual, ensure_ascii=False)
                if len(exp_s) > 64:
                    exp_s = exp_s[:61] + "..."
                if len(act_s) > 64:
                    act_s = act_s[:61] + "..."
                imgs = " / ".join(x for x in (b_rel, a_rel) if x)
                with open(self.report_path, "a", encoding="utf-8") as rf:
                    rf.write(
                        f"| {self.seq} | R{int(rnd)} | {phase} | {action_name} `{exp_s}` | `{act_s}` | {mark} | {recovery} ({imgs}) |\n"
                    )
            except Exception:
                pass
        return entry

    def summary_str(self) -> str:
        t = self.stats["total"]
        v = self.stats["verified"]
        m = self.stats["mismatches"]
        rb = self.stats["rollbacks"]
        rate = (100.0 * v / t) if t > 0 else 100.0
        return f"审计核对 {v}/{t} ({rate:.1f}%) | 偏差={m} 回退/重同步={rb} | 目录={self.run_dir}"
