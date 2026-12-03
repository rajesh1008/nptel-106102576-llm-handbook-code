"""Module 12: ReAct Tool-Calling Agents (JSON Schema Validation) & MiniGraphRAG.

Implements from scratch offline in Python (with networkx):
  - ToolSpec & ToolRegistry with strict JSON Schema validation (types, required
    fields, enum constraints, rejecting unknown keys & bool-as-int pitfalls)
  - Three deterministic offline tools:
      1. calculator (safe AST-based math evaluator, no eval())
      2. unit_converter (length, temperature, digital storage, FLOPs)
      3. kg_lookup (factual LLM architecture Knowledge Graph query)
  - ReActToolAgent: Deterministic Thought -> Action(JSON) -> Observation -> Final Answer
    execution loop with structured validation error recovery
  - MiniGraphRAG: Deterministic entity/relation extraction, NetworkX KG construction,
    greedy modularity community detection & summaries, 2-hop subgraph retrieval,
    and hybrid (TF-IDF + 2-hop Graph) scoring compared directly against flat chunk
    retrieval on multi-hop queries
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities


# =========================================================================
# Part 1: Strict JSON Schema Validator & Deterministic Offline Tool Registry
# =========================================================================


def validate_json_schema(args: Any, schema: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate tool arguments against a strict subset of JSON Schema."""
    if not isinstance(args, dict):
        return False, f"Arguments must be a JSON object, got {type(args).__name__}"

    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional_allowed = schema.get("additionalProperties", False)

    for req_key in required:
        if req_key not in args:
            return False, f"Missing required field '{req_key}'"

    if not additional_allowed:
        extra_keys = set(args.keys()) - set(properties.keys())
        if extra_keys:
            return False, f"Unexpected argument(s): {sorted(extra_keys)}"

    for key, val in args.items():
        if key not in properties:
            continue
        spec = properties[key]
        expected_type = spec.get("type")

        if expected_type == "string":
            if not isinstance(val, str):
                return False, f"Field '{key}' must be string, got {type(val).__name__}"
            if spec.get("minLength") is not None and len(val) < spec["minLength"]:
                return False, f"Field '{key}' must have length >= {spec['minLength']}"
        elif expected_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False, f"Field '{key}' must be number, got {type(val).__name__}"
            if not math.isfinite(float(val)):
                return False, f"Field '{key}' must be finite"
        elif expected_type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                return False, f"Field '{key}' must be integer, got {type(val).__name__}"
        elif expected_type == "boolean":
            if not isinstance(val, bool):
                return False, f"Field '{key}' must be boolean, got {type(val).__name__}"

        if "enum" in spec and val not in spec["enum"]:
            return False, f"Field '{key}' value {val!r} not in allowed enum {spec['enum']}"
        if "minimum" in spec and isinstance(val, (int, float)) and val < spec["minimum"]:
            return False, f"Field '{key}' ({val}) must be >= {spec['minimum']}"

    return True, "OK"


# Safe AST arithmetic evaluator (no Python eval())
_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log2": math.log2,
    "log10": math.log10,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large for safe evaluation")
        return float(_SAFE_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise ValueError("Keyword arguments not permitted in calculator")
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_ast_node(a) for a in node.args]
        return float(fn(*args))
    raise ValueError(f"Unsupported expression construct: {type(node).__name__}")


def tool_calculator(expression: str) -> Dict[str, Any]:
    """Safely evaluate a mathematical expression via AST traversal."""
    parsed = ast.parse(expression, mode="eval")
    result = _eval_ast_node(parsed)
    return {"expression": expression, "result": round(result, 8)}


_UNIT_GROUPS: Dict[str, Dict[str, float]] = {
    "length_m": {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3, "ft": 0.3048, "mi": 1609.344},
    "bytes": {"B": 1.0, "KB": 1024.0, "MB": 1024.0**2, "GB": 1024.0**3, "TB": 1024.0**4},
    "flops": {"FLOP": 1.0, "GFLOP": 1e9, "TFLOP": 1e12, "PFLOP": 1e15},
    "time_s": {"ms": 1e-3, "s": 1.0, "min": 60.0, "hr": 3600.0},
}


def tool_unit_converter(value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
    """Convert physical, storage, compute, or temperature units deterministically."""
    temp_units = {"C", "F", "K"}
    if from_unit in temp_units and to_unit in temp_units:
        if from_unit == "C":
            c_val = float(value)
        elif from_unit == "F":
            c_val = (float(value) - 32.0) * 5.0 / 9.0
        else:
            c_val = float(value) - 273.15

        if to_unit == "C":
            out_val = c_val
        elif to_unit == "F":
            out_val = c_val * 9.0 / 5.0 + 32.0
        else:
            out_val = c_val + 273.15
        return {"value": value, "from_unit": from_unit, "to_unit": to_unit, "converted": round(out_val, 6)}

    for group_map in _UNIT_GROUPS.values():
        if from_unit in group_map and to_unit in group_map:
            base = float(value) * group_map[from_unit]
            converted = base / group_map[to_unit]
            return {
                "value": value,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "converted": round(converted, 6),
            }

    raise ValueError(f"Incompatible or unknown unit conversion: '{from_unit}' -> '{to_unit}'")


AGENT_KG_FACTS: List[Tuple[str, str, str]] = [
    ("Llama-3-70B", "num_layers", "80"),
    ("Llama-3-70B", "num_kv_heads", "8"),
    ("Llama-3-70B", "head_dim", "128"),
    ("Llama-3-70B", "attention_type", "Grouped-Query Attention (GQA)"),
    ("Mixtral-8x7B", "num_experts", "8"),
    ("Mixtral-8x7B", "active_experts_per_token", "2"),
    ("Mixtral-8x7B", "developer", "Mistral AI"),
    ("DeepSeek-R1", "alignment_algorithm", "GRPO"),
    ("DeepSeek-R1", "developer", "DeepSeek AI"),
    ("FlashAttention-2", "author", "Tri Dao"),
    ("FlashAttention-2", "memory_hierarchy", "GPU SRAM tiling vs HBM"),
]


def tool_kg_lookup(entity: str, relation: Optional[str] = None) -> Dict[str, Any]:
    """Query the embedded factual LLM Knowledge Graph."""
    entity_low = entity.strip().lower()
    rel_low = relation.strip().lower() if relation else None
    matches = []
    for h, r, t in AGENT_KG_FACTS:
        if h.lower() == entity_low and (rel_low is None or r.lower() == rel_low):
            matches.append({"entity": h, "relation": r, "value": t})
    return {"entity": entity, "relation": relation, "facts": matches, "count": len(matches)}


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: Dict[str, Any]
    handler: Callable[..., Dict[str, Any]]


class ToolRegistry:
    """Typed registry enforcing strict JSON Schema validation before tool dispatch."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> List[str]:
        return sorted(self._tools.keys())

    def execute(self, tool_name: str, args: Any) -> Dict[str, Any]:
        if tool_name not in self._tools:
            return {
                "status": "error",
                "error_type": "UnknownToolError",
                "message": f"Tool '{tool_name}' not found. Available: {self.list_tools()}",
            }
        spec = self._tools[tool_name]
        ok, err_msg = validate_json_schema(args, spec.schema)
        if not ok:
            return {
                "status": "error",
                "error_type": "SchemaValidationError",
                "message": err_msg,
                "expected_schema": spec.schema,
            }
        try:
            result = spec.handler(**args)
            return {"status": "ok", "result": result}
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }


def build_default_tool_registry() -> ToolRegistry:
    """Create the default registry with calculator, unit_converter, and kg_lookup."""
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="calculator",
            description="Safely evaluate an arithmetic expression.",
            schema={
                "type": "object",
                "properties": {"expression": {"type": "string", "minLength": 1}},
                "required": ["expression"],
                "additionalProperties": False,
            },
            handler=tool_calculator,
        )
    )
    reg.register(
        ToolSpec(
            name="unit_converter",
            description="Convert units (length, bytes, FLOPs, time, temperature).",
            schema={
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string", "minLength": 1},
                    "to_unit": {"type": "string", "minLength": 1},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
            handler=tool_unit_converter,
        )
    )
    reg.register(
        ToolSpec(
            name="kg_lookup",
            description="Look up factual properties of an LLM entity in the Knowledge Graph.",
            schema={
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "minLength": 1},
                    "relation": {"type": "string", "minLength": 1},
                },
                "required": ["entity"],
                "additionalProperties": False,
            },
            handler=tool_kg_lookup,
        )
    )
    return reg


# =========================================================================
# Part 2: ReActToolAgent (Thought -> Action(JSON) -> Observation Loop)
# =========================================================================


@dataclass
class ReActStep:
    step_num: int
    thought: str
    action_raw: str
    observation: Optional[Dict[str, Any]] = None
    is_final: bool = False
    valid_call: bool = True


@dataclass
class AgentTrace:
    query: str
    steps: List[ReActStep] = field(default_factory=list)
    final_answer: str = ""
    num_tool_calls: int = 0
    num_errors: int = 0
    num_errors_recovered: int = 0
    success: bool = False


class ReActToolAgent:
    """Deterministic offline ReAct engine with JSON action parsing and error recovery."""

    def __init__(self, registry: Optional[ToolRegistry] = None, max_steps: int = 8) -> None:
        self.registry = registry if registry is not None else build_default_tool_registry()
        self.max_steps = max_steps

    def run(
        self,
        query: str,
        planner: Callable[[str, List[ReActStep]], Tuple[str, str]],
    ) -> AgentTrace:
        """Execute a Thought -> Action(JSON) -> Observation loop using `planner`.

        `planner(query, history)` returns `(thought, action_json_str)`, where
        `action_json_str` is either:
          - `{"action": "<tool_name>", "args": {...}}`
          - `{"action": "final_answer", "answer": "..."}`
        """
        trace = AgentTrace(query=query)
        had_pending_error = False

        for step_idx in range(1, self.max_steps + 1):
            thought, action_raw = planner(query, trace.steps)

            # Parse JSON action strictly
            try:
                action_obj = json.loads(action_raw)
                if not isinstance(action_obj, dict) or "action" not in action_obj:
                    raise ValueError("Action JSON must be an object containing an 'action' field")
            except Exception as exc:  # noqa: BLE001
                obs = {
                    "status": "error",
                    "error_type": "JSONParseError",
                    "message": str(exc),
                }
                trace.num_errors += 1
                had_pending_error = True
                trace.steps.append(
                    ReActStep(
                        step_num=step_idx,
                        thought=thought,
                        action_raw=action_raw,
                        observation=obs,
                        is_final=False,
                        valid_call=False,
                    )
                )
                continue

            action_name = action_obj["action"]
            if action_name == "final_answer":
                answer = str(action_obj.get("answer", ""))
                trace.final_answer = answer
                trace.success = True
                trace.steps.append(
                    ReActStep(
                        step_num=step_idx,
                        thought=thought,
                        action_raw=action_raw,
                        observation=None,
                        is_final=True,
                        valid_call=True,
                    )
                )
                break

            args = action_obj.get("args", None)
            trace.num_tool_calls += 1
            obs = self.registry.execute(str(action_name), args)
            is_valid = obs.get("status") == "ok"

            if not is_valid:
                trace.num_errors += 1
                had_pending_error = True
            elif had_pending_error:
                trace.num_errors_recovered += 1
                had_pending_error = False

            trace.steps.append(
                ReActStep(
                    step_num=step_idx,
                    thought=thought,
                    action_raw=action_raw,
                    observation=obs,
                    is_final=False,
                    valid_call=is_valid,
                )
            )

        return trace


def kv_cache_memory_planner(query: str, history: List[ReActStep]) -> Tuple[str, str]:
    """Deterministic multi-step planner with intentional schema-error recovery.

    Task: Compute total FP16 KV-cache memory (in GB) for Llama-3-70B at 8,192 tokens.
    Step 1: Look up Llama-3-70B architectural parameters via kg_lookup.
    Step 2: Intentionally pass a wrong argument type to calculator (triggers
            SchemaValidationError) to demonstrate automated error recovery.
    Step 3: Recover by sending valid expression string to calculator (total bytes).
    Step 4: Convert bytes to GB via unit_converter.
    Step 5: Emit grounded final_answer.
    """
    n = len(history)
    if n == 0:
        return (
            "Retrieve Llama-3-70B layer count, KV head count, and head dimension from the KG.",
            json.dumps({"action": "kg_lookup", "args": {"entity": "Llama-3-70B"}}),
        )
    if n == 1:
        # Deliberate schema error: passing numeric list / wrong field name to test validation loop
        return (
            "Compute KV cache bytes: 2 (K&V) * layers * kv_heads * head_dim * seq_len * 2 bytes (FP16).",
            json.dumps({"action": "calculator", "args": {"expression": 2 * 80 * 8 * 128 * 8192 * 2}}),
        )
    if n == 2 and history[-1].observation and history[-1].observation.get("status") == "error":
        facts = {f["relation"]: f["value"] for f in history[0].observation["result"]["facts"]}
        expr = f"2 * {facts['num_layers']} * {facts['num_kv_heads']} * {facts['head_dim']} * 8192 * 2"
        return (
            f"Recovered from {history[-1].observation['error_type']}: pass expression as a string.",
            json.dumps({"action": "calculator", "args": {"expression": expr}}),
        )
    if n == 3:
        total_bytes = history[-1].observation["result"]["result"]
        return (
            "Convert KV cache size from bytes (B) to gigabytes (GB).",
            json.dumps(
                {
                    "action": "unit_converter",
                    "args": {"value": total_bytes, "from_unit": "B", "to_unit": "GB"},
                }
            ),
        )
    gb_val = history[-1].observation["result"]["converted"]
    return (
        "All tool observations verified; produce final grounded answer.",
        json.dumps(
            {
                "action": "final_answer",
                "answer": f"Llama-3-70B FP16 KV cache at 8,192 tokens requires {gb_val:.2f} GB.",
            }
        ),
    )


# =========================================================================
# Part 3: MiniGraphRAG (Entity Extraction + 2-Hop Community Subgraph + Hybrid)
# =========================================================================


GRAPHRAG_CORPUS: List[Dict[str, str]] = [
    {
        "id": "D1",
        "text": "Vaswani et al. at Google Brain introduced the Transformer architecture in 2017 using multi-head self-attention.",
    },
    {
        "id": "D2",
        "text": "The Transformer relies on scaled dot-product attention, whose quadratic memory traffic motivated FlashAttention.",
    },
    {
        "id": "D3",
        "text": "Tri Dao developed FlashAttention at Stanford to exploit GPU SRAM tiling and minimize slow HBM reads and writes.",
    },
    {
        "id": "D4",
        "text": "DeepSeek AI introduced Multi-head Latent Attention (MLA) in DeepSeek-V2 to compress KV cache representations.",
    },
    {
        "id": "D5",
        "text": "DeepSeek AI subsequently trained DeepSeek-R1 for step-by-step mathematical and coding reasoning.",
    },
    {
        "id": "D6",
        "text": "DeepSeek-R1 is aligned using GRPO, which eliminates the critic network via group-normalized relative advantages.",
    },
    {
        "id": "D7",
        "text": "Mistral AI released Mixtral-8x7B, a Sparse MoE language model routing each token to two of eight experts.",
    },
    {
        "id": "D8",
        "text": "Sparse MoE uses a Switch load-balancing auxiliary loss to prevent router collapse across expert networks.",
    },
    {
        "id": "D9",
        "text": "Hoffmann et al. at DeepMind derived the Chinchilla compute-optimal scaling laws balancing parameters and tokens.",
    },
    {
        "id": "D10",
        "text": "Chinchilla showed that 20 training tokens per parameter minimizes pretraining loss under a fixed FLOP budget.",
    },
    {
        "id": "D11",
        "text": "Albert Gu and Tri Dao designed Mamba, a Selective State Space Model with linear-time recurrent scanning.",
    },
    {
        "id": "D12",
        "text": "Mamba replaces quadratic attention with input-dependent ZOH discretization to solve selective copying tasks.",
    },
]

# Canonical entities & aliases for deterministic offline entity extraction
ENTITY_ALIASES: Dict[str, List[str]] = {
    "Vaswani": ["vaswani"],
    "Google Brain": ["google brain"],
    "Transformer": ["transformer"],
    "FlashAttention": ["flashattention", "flash attention"],
    "Tri Dao": ["tri dao"],
    "GPU SRAM": ["gpu sram", "sram tiling", "hbm"],
    "DeepSeek AI": ["deepseek ai"],
    "Multi-head Latent Attention": ["multi-head latent attention", "mla"],
    "DeepSeek-V2": ["deepseek-v2"],
    "DeepSeek-R1": ["deepseek-r1"],
    "GRPO": ["grpo", "group-normalized relative advantages", "critic network"],
    "Mistral AI": ["mistral ai"],
    "Mixtral-8x7B": ["mixtral-8x7b", "mixtral"],
    "Sparse MoE": ["sparse moe"],
    "Switch Aux Loss": ["switch load-balancing", "router collapse"],
    "DeepMind": ["deepmind"],
    "Chinchilla": ["chinchilla"],
    "Mamba": ["mamba", "selective state space model"],
}

# Explicit typed KG edges derived from corpus documents (doc_id, head, relation, tail)
CORPUS_RELATIONS: List[Tuple[str, str, str, str]] = [
    ("D1", "Vaswani", "affiliated_with", "Google Brain"),
    ("D1", "Vaswani", "invented", "Transformer"),
    ("D1", "Google Brain", "invented", "Transformer"),
    ("D2", "Transformer", "optimized_by", "FlashAttention"),
    ("D3", "Tri Dao", "developed", "FlashAttention"),
    ("D3", "FlashAttention", "exploits", "GPU SRAM"),
    ("D4", "DeepSeek AI", "invented", "Multi-head Latent Attention"),
    ("D4", "DeepSeek-V2", "uses", "Multi-head Latent Attention"),
    ("D4", "DeepSeek AI", "developed", "DeepSeek-V2"),
    ("D5", "DeepSeek AI", "developed", "DeepSeek-R1"),
    ("D6", "DeepSeek-R1", "aligned_with", "GRPO"),
    ("D7", "Mistral AI", "developed", "Mixtral-8x7B"),
    ("D7", "Mixtral-8x7B", "uses", "Sparse MoE"),
    ("D8", "Sparse MoE", "regularized_by", "Switch Aux Loss"),
    ("D9", "DeepMind", "published", "Chinchilla"),
    ("D11", "Tri Dao", "co_designed", "Mamba"),
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class MiniGraphRAG:
    """Offline GraphRAG combining Entity KG, 2-hop Community Subgraphs & Hybrid TF-IDF."""

    def __init__(self, documents: List[Dict[str, str]] = GRAPHRAG_CORPUS) -> None:
        self.documents = {doc["id"]: doc["text"] for doc in documents}
        self.doc_ids = [doc["id"] for doc in documents]
        self.graph = nx.Graph()
        self.entity_to_docs: Dict[str, Set[str]] = {e: set() for e in ENTITY_ALIASES}
        self.doc_to_entities: Dict[str, Set[str]] = {}
        self.communities: List[Set[str]] = []
        self.entity_to_community: Dict[str, int] = {}
        self.community_summaries: Dict[int, str] = {}

        # TF-IDF index for flat chunk retrieval baseline
        self._doc_tf: Dict[str, Dict[str, float]] = {}
        self._idf: Dict[str, float] = {}

        self._build_indices()

    def extract_entities(self, text: str) -> List[str]:
        """Deterministically extract canonical entities mentioned in `text`."""
        text_low = text.lower()
        found: List[str] = []
        for canonical, aliases in ENTITY_ALIASES.items():
            if any(alias in text_low for alias in aliases):
                found.append(canonical)
        return found

    def _build_indices(self) -> None:
        # 1. Build TF-IDF vectors for flat chunk retrieval
        df: Dict[str, int] = {}
        for doc_id, text in self.documents.items():
            toks = _tokenize(text)
            counts: Dict[str, int] = {}
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
            total = max(len(toks), 1)
            self._doc_tf[doc_id] = {t: c / total for t, c in counts.items()}
            for t in counts:
                df[t] = df.get(t, 0) + 1

        n_docs = len(self.documents)
        self._idf = {t: math.log((n_docs + 1) / (freq + 1)) + 1.0 for t, freq in df.items()}

        # 2. Extract per-document entities and populate KG nodes/edges
        for doc_id, text in self.documents.items():
            ents = self.extract_entities(text)
            self.doc_to_entities[doc_id] = set(ents)
            for e in ents:
                self.entity_to_docs[e].add(doc_id)
                self.graph.add_node(e)

        for doc_id, h, rel, t in CORPUS_RELATIONS:
            self.graph.add_edge(h, t, relation=rel, doc_id=doc_id)
            self.entity_to_docs.setdefault(h, set()).add(doc_id)
            self.entity_to_docs.setdefault(t, set()).add(doc_id)

        # 3. Community detection (greedy modularity) + community summaries
        raw_comms = list(greedy_modularity_communities(self.graph))
        # Sort deterministically for reproducibility
        self.communities = sorted(
            [set(c) for c in raw_comms],
            key=lambda s: (-len(s), sorted(s)[0]),
        )
        for cid, members in enumerate(self.communities):
            for node in members:
                self.entity_to_community[node] = cid
            edges_desc = []
            for u, v, data in self.graph.subgraph(members).edges(data=True):
                edges_desc.append(f"{u} --[{data.get('relation', 'related')}]--> {v}")
            self.community_summaries[cid] = (
                f"Community {cid} ({len(members)} entities: {', '.join(sorted(members))}): "
                + "; ".join(sorted(edges_desc))
            )

    def flat_chunk_retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Standard flat TF-IDF cosine retrieval over document chunks (no graph)."""
        q_toks = _tokenize(query)
        q_counts: Dict[str, int] = {}
        for tok in q_toks:
            q_counts[tok] = q_counts.get(tok, 0) + 1
        q_len = max(len(q_toks), 1)
        q_vec = {t: (c / q_len) * self._idf.get(t, 1.0) for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) + 1e-12

        scored: List[Tuple[str, float]] = []
        for doc_id in self.doc_ids:
            d_vec = {t: tf * self._idf[t] for t, tf in self._doc_tf[doc_id].items()}
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) + 1e-12
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            scored.append((doc_id, dot / (q_norm * d_norm)))

        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

    def retrieve_2hop_subgraph(self, query: str, max_hops: int = 2) -> Dict[str, Any]:
        """Extract seed entities from query and traverse up to `max_hops` in the KG."""
        seeds = self.extract_entities(query)
        hop_distances: Dict[str, int] = {}
        for seed in seeds:
            if seed in self.graph:
                lengths = nx.single_source_shortest_path_length(self.graph, seed, cutoff=max_hops)
                for node, dist in lengths.items():
                    if node not in hop_distances or dist < hop_distances[node]:
                        hop_distances[node] = dist

        sub_nodes = sorted(hop_distances.keys())
        sub_edges = []
        for u, v, data in self.graph.subgraph(sub_nodes).edges(data=True):
            sub_edges.append((u, data.get("relation", "related"), v, data.get("doc_id", "")))

        relevant_comms = sorted(
            {self.entity_to_community[n] for n in sub_nodes if n in self.entity_to_community}
        )
        return {
            "seed_entities": seeds,
            "hop_distances": hop_distances,
            "subgraph_nodes": sub_nodes,
            "subgraph_edges": sorted(sub_edges),
            "community_ids": relevant_comms,
            "community_summaries": [self.community_summaries[cid] for cid in relevant_comms],
        }

    def hybrid_graph_retrieve(
        self, query: str, top_k: int = 3, alpha: float = 0.65, max_hops: int = 2
    ) -> Dict[str, Any]:
        """Hybrid scoring combining flat TF-IDF similarity and 2-hop KG proximity.

        Score_hybrid(q, d) = (1 - alpha) * Sim_tfidf(q, d) + alpha * Score_graph(q, d)
        where Score_graph rewards documents linked to 0-hop, 1-hop, and 2-hop KG nodes
        and edges along paths originating from the query's seed entities.
        """
        flat_all = dict(self.flat_chunk_retrieve(query, top_k=len(self.doc_ids)))
        sub = self.retrieve_2hop_subgraph(query, max_hops=max_hops)
        hop_dist: Dict[str, int] = sub["hop_distances"]

        # Weight documents by best proximity of their entities and traversed KG edges
        hop_weights = {0: 1.0, 1: 0.75, 2: 0.55}
        raw_graph_scores: Dict[str, float] = {doc_id: 0.0 for doc_id in self.doc_ids}

        # Credit edges inside the 2-hop subgraph directly to their supporting evidence docs
        for u, _, v, doc_id in sub["subgraph_edges"]:
            if doc_id in raw_graph_scores:
                min_hop = min(hop_dist.get(u, 99), hop_dist.get(v, 99))
                raw_graph_scores[doc_id] += hop_weights.get(min_hop, 0.25)

        # Also credit entity mentions inside the 2-hop neighborhood
        for node, dist in hop_dist.items():
            for doc_id in self.entity_to_docs.get(node, set()):
                raw_graph_scores[doc_id] += 0.5 * hop_weights.get(dist, 0.2)

        max_g = max(raw_graph_scores.values()) if raw_graph_scores else 0.0
        norm_graph = {
            doc_id: (s / max_g if max_g > 0 else 0.0) for doc_id, s in raw_graph_scores.items()
        }

        hybrid_scored: List[Tuple[str, float, float, float]] = []
        for doc_id in self.doc_ids:
            tf_s = flat_all[doc_id]
            gr_s = norm_graph[doc_id]
            comb = (1.0 - alpha) * tf_s + alpha * gr_s
            hybrid_scored.append((doc_id, comb, tf_s, gr_s))

        hybrid_scored.sort(key=lambda x: (-x[1], x[0]))
        return {
            "results": hybrid_scored[:top_k],
            "subgraph": sub,
        }


# =========================================================================
# Demo Entrypoint
# =========================================================================


def demo() -> None:
    print("=" * 72)
    print("MODULE 12: REACT TOOL-CALLING AGENT & MINIGRAPHRAG")
    print("=" * 72)

    # --- 1. ReAct Tool Agent with Schema Validation & Error Recovery ---
    print("\n--- 1. ReActToolAgent (Strict JSON Schema + Automated Error Recovery) ---")
    agent = ReActToolAgent()
    query = "Calculate the FP16 KV-cache memory (in GB) for Llama-3-70B at 8,192 tokens."
    trace = agent.run(query, planner=kv_cache_memory_planner)

    print(f"Query: {query}")
    for step in trace.steps:
        status = "FINAL" if step.is_final else ("OK" if step.valid_call else "ERROR")
        print(f"  Step {step.step_num} [{status}]")
        print(f"    Thought    : {step.thought}")
        print(f"    Action     : {step.action_raw}")
        if step.observation is not None:
            print(f"    Observation: {json.dumps(step.observation)}")
    print(
        f"Trace Summary: success={trace.success} | tool_calls={trace.num_tool_calls} "
        f"| errors={trace.num_errors} | errors_recovered={trace.num_errors_recovered}"
    )
    print(f"Final Answer : {trace.final_answer}")

    # --- 2. MiniGraphRAG vs Flat Chunk Retrieval on a Multi-Hop Query ---
    print("\n--- 2. MiniGraphRAG (2-Hop KG + Communities) vs Flat Chunk Retrieval ---")
    grag = MiniGraphRAG()
    print(
        f"KG Stats: {grag.graph.number_of_nodes()} entities, "
        f"{grag.graph.number_of_edges()} edges, {len(grag.communities)} detected communities"
    )

    mh_query = (
        "Which critic-free alignment method is used by the reasoning model built "
        "by the creators of Multi-head Latent Attention?"
    )
    gold_evidence = {"D4", "D5", "D6"}

    flat_top3 = grag.flat_chunk_retrieve(mh_query, top_k=3)
    hybrid_out = grag.hybrid_graph_retrieve(mh_query, top_k=3, alpha=0.65, max_hops=2)
    hybrid_top3 = hybrid_out["results"]

    flat_ids = [d for d, _ in flat_top3]
    hybrid_ids = [d for d, _, _, _ in hybrid_top3]
    flat_recall = len(set(flat_ids) & gold_evidence) / len(gold_evidence)
    hybrid_recall = len(set(hybrid_ids) & gold_evidence) / len(gold_evidence)

    print(f"\nMulti-hop Query: {mh_query}")
    print(f"Gold 2-Hop Evidence Docs: {sorted(gold_evidence)}")
    print(f"Seed Entities Extracted : {hybrid_out['subgraph']['seed_entities']}")
    print(f"2-Hop Subgraph Nodes    : {hybrid_out['subgraph']['subgraph_nodes']}")
    print(f"Community Summary       : {hybrid_out['subgraph']['community_summaries'][0]}")
    print(
        f"Flat TF-IDF Top-3       : {[(d, round(s, 4)) for d, s in flat_top3]} "
        f"| Multi-hop Recall@3 = {flat_recall*100:.1f}%"
    )
    print(
        f"MiniGraphRAG Top-3      : {[(d, round(s, 4)) for d, s, _, _ in hybrid_top3]} "
        f"| Multi-hop Recall@3 = {hybrid_recall*100:.1f}%"
    )


if __name__ == "__main__":
    demo()
