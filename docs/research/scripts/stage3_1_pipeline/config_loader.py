"""Configuration loader, Stage 3.0 schema validator, and reproducibility setup."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


CANONICAL_CLASS_ORDER: Tuple[str, ...] = (
    "bacterial_leaf_blight",
    "blast",
    "brown_spot",
    "normal",
)


def sha256_file(path: str | Path) -> str:
    """Compute uppercase SHA-256 hex digest for a file without loading it all into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _strip_yaml_comment(line: str) -> str:
    """Strip unquoted '#' inline comments safely."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _split_inline_items(inner: str) -> List[str]:
    """Split comma-separated YAML inline list items respecting quotes."""
    items: List[str] = []
    cur: List[str] = []
    in_single = False
    in_double = False
    for ch in inner:
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
        elif ch == "," and not in_single and not in_double:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar or inline list into Python native types."""
    val = raw.strip()
    if val == "" or val in {"null", "Null", "NULL", "~"}:
        return None
    if val in {"true", "True", "TRUE"}:
        return True
    if val in {"false", "False", "FALSE"}:
        return False
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(x) for x in _split_inline_items(inner)]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if re.fullmatch(r"[+-]?\d+", val):
        return int(val)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", val):
        return float(val)
    return val


def parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Pure-stdlib YAML subset parser fallback used when PyYAML is not installed."""
    tokenized: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokenized.append((indent, cleaned.strip()))

    def parse_block(idx: int, min_indent: int) -> Tuple[Any, int]:
        if idx >= len(tokenized):
            return {}, idx
        first_indent, first_content = tokenized[idx]
        if first_content.startswith("- "):
            out_list: List[Any] = []
            while idx < len(tokenized):
                indent, content = tokenized[idx]
                if indent < min_indent or not content.startswith("- "):
                    break
                if indent > first_indent:
                    break
                item_raw = content[2:].strip()
                out_list.append(_parse_scalar(item_raw))
                idx += 1
            return out_list, idx

        out_dict: Dict[str, Any] = {}
        while idx < len(tokenized):
            indent, content = tokenized[idx]
            if indent < min_indent or indent < first_indent:
                break
            if content.startswith("- "):
                break
            colon_idx = content.find(":")
            if colon_idx == -1:
                raise ValueError(f"Invalid YAML line: {content!r}")
            key = content[:colon_idx].strip()
            rest = content[colon_idx + 1 :].strip()
            idx += 1
            if rest == "":
                if idx < len(tokenized) and tokenized[idx][0] > indent:
                    child, idx = parse_block(idx, tokenized[idx][0])
                    out_dict[key] = child
                else:
                    out_dict[key] = {}
            else:
                out_dict[key] = _parse_scalar(rest)
        return out_dict, idx

    parsed, _ = parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML configuration must be a mapping.")
    return parsed


def load_config(config_path: str | Path) -> Tuple[Dict[str, Any], str]:
    """Load Stage 3.0 YAML (or JSON) config using PyYAML if present, else stdlib parser."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    text = path.read_text(encoding="utf-8")

    if path.suffix.lower() == ".json":
        cfg = json.loads(text)
        parser_used = "stdlib.json"
    else:
        try:
            import yaml  # type: ignore

            cfg = yaml.safe_load(text)
            parser_used = "PyYAML"
        except ImportError:
            cfg = parse_simple_yaml(text)
            parser_used = "stdlib_yaml_fallback"

    validate_config(cfg)
    return cfg, parser_used


def validate_config(cfg: Dict[str, Any]) -> None:
    """Verify mandatory Stage 3.0 configuration sections and canonical class order."""
    required_sections = (
        "experiment",
        "dataset",
        "model",
        "preprocessing",
        "augmentation",
        "training_proposed",
        "reproducibility",
        "licensing_gate",
    )
    for sec in required_sections:
        if sec not in cfg:
            raise KeyError(f"Missing required config section: {sec}")

    class_names = tuple(cfg["dataset"]["class_mapping"]["class_names"])
    if class_names != CANONICAL_CLASS_ORDER:
        raise ValueError(f"Class order mismatch: {class_names} != {CANONICAL_CLASS_ORDER}")

    class_to_idx = cfg["dataset"]["class_mapping"]["class_to_idx"]
    expected_map = {name: idx for idx, name in enumerate(CANONICAL_CLASS_ORDER)}
    if {k: int(v) for k, v in class_to_idx.items()} != expected_map:
        raise ValueError(f"class_to_idx mismatch: {class_to_idx} != {expected_map}")

    if int(cfg["model"]["num_classes"]) != len(CANONICAL_CLASS_ORDER):
        raise ValueError("model.num_classes must equal 4")


def apply_reproducibility_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Apply deterministic RNG seeds and PyTorch execution flags."""
    rep = cfg["reproducibility"]
    seed = int(rep["seed"])
    os.environ["PYTHONHASHSEED"] = str(int(rep.get("python_hash_seed", seed)))
    if "cublas_workspace_config" in rep:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(rep["cublas_workspace_config"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cudnn_det = bool(rep.get("cudnn_deterministic", True))
    cudnn_bench = bool(rep.get("cudnn_benchmark", False))
    torch.backends.cudnn.deterministic = cudnn_det
    torch.backends.cudnn.benchmark = cudnn_bench

    det_algo = bool(rep.get("torch_deterministic_algorithms", True))
    torch.use_deterministic_algorithms(det_algo, warn_only=True)

    return {
        "seed": seed,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_available": torch.cuda.is_available(),
    }


def resolve_runtime_profile(cfg: Dict[str, Any], prefer_cloud: bool = False) -> Dict[str, Any]:
    """Select local CPU or cloud profile while enforcing the Stage 2.2 cloud gate."""
    profiles = cfg["training_proposed"]["environment_profiles"]
    if prefer_cloud:
        cloud_cfg = profiles["cloud_tesla_t4_if_later_authorized"]
        if not bool(cloud_cfg.get("cloud_upload_authorized", False)):
            raise PermissionError(
                "Cloud execution/upload is BLOCKED by Stage 2.2 (Unclear; clarification required)."
            )
        return dict(cloud_cfg)
    return dict(profiles["local_cpu_authorized_fallback"])
