"""Persistence layer for iteration records and tree nodes inside a run directory."""

from __future__ import annotations

import re
from pathlib import Path

from src.core.schema import IterationRecord, TreeNode


class Store:
    """Save and load ordered IterationRecord JSON files in a run directory."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)

    def save(self, record: IterationRecord) -> None:
        """Persist an IterationRecord as an ordered JSON file."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.run_dir / f"iteration_{record.index:03d}.json"
        file_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    def load_history(self) -> list[IterationRecord]:
        """Load all saved IterationRecord files ordered by iteration index."""
        if not self.run_dir.exists():
            return []
        records: list[IterationRecord] = []
        for path in sorted(self.run_dir.glob("iteration_*.json")):
            records.append(
                IterationRecord.model_validate_json(path.read_text(encoding="utf-8"))
            )
        records.sort(key=lambda r: r.index)
        return records

    def save_tree_node(self, node: TreeNode) -> None:
        """Persist a TreeNode JSON file under ``run_dir/tree``."""
        tree_dir = self.run_dir / "tree"
        tree_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", node.node_id).strip("._") or "node"
        file_path = tree_dir / f"{safe_id}.json"
        file_path.write_text(node.model_dump_json(indent=2), encoding="utf-8")

    def load_tree_nodes(self) -> list[TreeNode]:
        """Load all saved TreeNode files from ``run_dir/tree``."""
        tree_dir = self.run_dir / "tree"
        if not tree_dir.exists():
            return []
        nodes: list[TreeNode] = []
        for path in sorted(tree_dir.glob("*.json")):
            nodes.append(TreeNode.model_validate_json(path.read_text(encoding="utf-8")))
        return nodes
