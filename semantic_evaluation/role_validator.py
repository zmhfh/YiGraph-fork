#!/usr/bin/env python3
"""Conservative fixed-state factual/code validators; no model or GPU calls.

Environment: YIGRAPH_VALIDATOR_MASTER, YIGRAPH_VALIDATOR_EVIDENCE_ROOT,
YIGRAPH_VALIDATOR_TOOLS, YIGRAPH_VALIDATOR_EXEC_PY, YIGRAPH_VALIDATOR_PROJECT,
YIGRAPH_VALIDATOR_TIMEOUT. Unsupported cases remain false in the denominator.
"""

import argparse
import ast
from collections import Counter
import copy
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace


NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?"
CHINESE_NUMBER = r"[负零〇一二两三四五六七八九十百千万亿点壹贰叁肆伍陆柒捌玖拾佰仟萬億]+"
LABELS = {
    "incoming_count": ["收款笔数", "收入笔数", "收款交易数", "入账笔数"],
    "incoming_amount": ["收款记录金额合计", "收款金额合计", "收款金额", "收入总额"],
    "outgoing_count": ["付款笔数", "支出笔数", "付款交易数", "出账笔数"],
    "outgoing_amount": ["付款记录金额合计", "付款金额合计", "付款金额", "支出总额"],
    "net_inflow": ["净流入记录金额", "净流入金额", "净流入", "净收入"],
    "payer_count": ["不同付款来源数", "不同付款来源数量", "不同付款方数量"],
    "weak_component_count": ["忽略方向的连通块数（含孤立节点）", "弱连通分量数", "弱连通块数"],
    "weak_largest_size": ["最大弱连通块节点数", "最大弱连通分量大小"],
    "strong_component_count": ["强连通群数（含单节点）", "强连通分量数", "强连通群数"],
    "strong_largest_size": ["最大强连通群节点数", "最大强连通分量大小"],
    "weak_sample_members": ["最大弱连通块成员例子"],
    "strong_sample_members": ["最大强连通群成员例子"],
    "component_count": ["分量总数（含单节点）", "连通分量数"],
    "largest_size": ["最大分量的节点数"],
    "reachable_count": ["排除起点后的不同可达节点数", "排除起点后的可达节点数"],
    "neighbor_count": ["不同一跳邻居数", "邻居数量", "邻居数"],
    "actual_neighbor_edges": ["邻居之间的实际无向连边数", "邻居之间的实际关系数"],
    "possible_neighbor_edges": ["邻居之间的可能无向连边数", "邻居之间的可能关系数"],
    "closure_ratio": ["无权闭合比例", "邻居闭合比例"],
    "group_size": ["包含指定节点的群规模", "选定群的节点数"],
    "count": ["符合条件的节点数", "符合条件的节点数量"],
    "legs": ["链路段数", "航段数"], "transfers": ["中间节点数", "中转次数"],
    "minimum_hops_legs": ["最少段数链的段数"],
    "minimum_hops_amount": ["最少段数链的累计记录金额"],
    "minimum_amount_legs": ["累计金额最小链的段数"],
    "minimum_amount_total": ["最小累计记录金额"],
    "node_count": ["节点数"], "relationship_count": ["原始关系数", "关系数"],
    "returned_count": ["本次返回的记录数", "本次返回记录数", "返回记录数"],
    "selected_count": ["完整入选节点数量"],
    "sample_members": ["成员完整标识例子", "成员标识示例"],
    "sample_nodes": ["节点完整标识例子"], "nodes": ["全部符合条件的完整标识"],
    "node_ids": ["全部入选节点完整标识"],
    "common_nodes": ["去重后的共同邻居完整标识"],
    "node": ["已核对节点属性", "已核对节点字段"],
    "records": ["实际关系记录"], "paths": ["实际节点链及跳数", "实际节点链"],
    "path": ["实际节点链"], "path_examples": ["真实路径示例"],
    "minimum_hops_path": ["最少段数节点链"],
    "minimum_amount_path": ["累计记录金额最小的节点链"],
}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source record leaves the configured master")
    return path


def same(actual, expected, key=""):
    if isinstance(expected, bool) or expected is None:
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)):
        if isinstance(actual, bool):
            return False
        try:
            a = Decimal(str(actual).replace(",", ""))
            b = Decimal(str(expected))
            if not a.is_finite() or not b.is_finite():
                return False
            if "amount" in key or key == "net_inflow":
                return a.quantize(Decimal(".01")) == b.quantize(Decimal(".01"))
            if isinstance(expected, int):
                return a == b
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-8)
        except (ValueError, TypeError, InvalidOperation):
            return False
    if isinstance(expected, dict):
        return isinstance(actual, dict) and set(actual) == set(expected) and all(
            same(actual[k], v, k) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            same(a, b, key) for a, b in zip(actual, expected))
    return actual == expected


def pointer(value, path):
    if path == "":
        return value
    if not path.startswith("/"):
        raise ValueError("Expected a JSON pointer")
    for part in path[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def loaded(record, metadata):
    root = Path(os.environ["YIGRAPH_VALIDATOR_MASTER"]).resolve()
    call_path = contained(root, metadata["call_record"])
    episode_path = contained(root, metadata["episode_record"])
    if metadata.get("call_record_sha256") and sha(call_path) != metadata["call_record_sha256"]:
        raise ValueError("The provenance call changed after data preparation")
    call, episode = read(call_path), read(episode_path)
    if call["role"] != metadata["role"] or (call.get("purpose") or call.get("task")) != metadata["task"]:
        raise ValueError("Role/task differs from the recorded call")
    if record["messages"] != call["messages"]:
        raise ValueError("Validator input differs from the exact recorded visible messages")
    snapshot = call.get("state_artifacts_at_call", {})
    if set(snapshot) != set(call.get("available_artifact_ids", snapshot)):
        raise ValueError("At-call artifact identity set differs")
    if any(item.get("source_step_id", 0) > call["step"] for item in snapshot.values()):
        raise ValueError("A future artifact appears in the at-call snapshot")
    return SimpleNamespace(root=root, call=call, episode=episode, snapshot=snapshot,
        context=call.get("context", {}), metadata=metadata,
        provenance={"call": {"path": str(call_path), "sha256": sha(call_path)},
                    "episode": {"path": str(episode_path), "sha256": sha(episode_path)}})


def verdict(passed=False, supported=True, reason="", **details):
    return {"passed": bool(passed), "supported": bool(supported), "reason": reason, **details}


def helpers():
    value = os.environ.get("YIGRAPH_VALIDATOR_TOOLS")
    if not value:
        return None
    root = Path(value).resolve()
    if (root / "scripts/supplement_20261207").is_dir():
        root = root / "scripts"
    sys.path.insert(0, str(root))
    return importlib.import_module("supplement_20261207.reports")


def graph_payload(source):
    path = contained(source.root, source.episode["graph"]["path"])
    payload = read(path)
    if digest(payload) != source.episode["graph"]["sha256"]:
        raise ValueError("Saved full graph differs from its content identity")
    source.provenance["graph"] = {"path": str(path), "sha256": sha(path)}
    return payload


def legacy_query_view(source, view):
    """Verify old query vocabularies from actual rows and the full saved graph.

    r3 uses database_result/selection claims; supp28 uses value and omits the
    later node_ids field. Only these recorded contracts enter this adapter.
    Expected values still must equal a fresh source/actual-row calculation.
    """
    import networkx as nx
    helpers()  # Establish the existing packaged-tools import path.
    query = importlib.import_module("supplement_20261207.query_verification")
    case = restored_case(source)
    graph, args, kind = case.graph, case.arguments, case.query_kind
    prefix = [e for e in source.episode["executions"] if e["step"] <= source.call["step"]
              and e.get("artifact_id") in source.snapshot]
    owners = {e["artifact_id"]: e for e in prefix}

    def produced(claim, wanted):
        aid = claim["artifact_id"]
        if aid not in source.snapshot or aid not in owners:
            raise ValueError("Legacy query witness was not visible at this call")
        execution = owners[aid]
        if not execution.get("success") or execution["action"]["name"] != wanted:
            raise ValueError("Legacy query witness has the wrong actual producer")
        artifact = source.snapshot[aid]
        if wanted != "pagerank":
            if execution["action"]["type"] != "graph_query":
                raise ValueError("Legacy database witness is not a graph query")
            if artifact["value"].get("results") != execution["response"].get("results"):
                raise ValueError("Legacy query artifact differs from its actual response")
            if claim.get("path", "") not in {"/results", "/results/0"}:
                raise ValueError("Legacy query claim does not select actual result rows")
        return aid, execution, artifact

    def selection():
        selected = args["selected_ids"]
        matches = []
        for execution in prefix:
            if not execution.get("success") or execution["action"]["name"] != "node_lookup":
                continue
            rows = execution["response"].get("results", [])
            if [query.canonical_node(row) for row in rows] == selected:
                params = execution["response"].get("params", execution["action"].get("parameters", {}))
                if (params.get("conditions") == args["conditions"] and params.get("order_by") == "node_key"
                        and params.get("order_direction", "ASC") == "ASC" and params.get("limit") == args["limit"]):
                    matches.append(execution["artifact_id"])
        wanted = sorted(n for n, props in graph.nodes(data=True)
                        if all(props.get(k) == v for k, v in args["conditions"].items()))[:args["limit"]]
        if selected != wanted or not matches:
            raise ValueError("Legacy full selection differs from the declared source condition/order/limit")
        return matches

    base = source.episode["case"].get("query_kind") is not None and not source.episode["case"].get("profile")
    claims = view["claims"]
    if kind == "subgraph_by_nodes" and base:
        selection_ids = selection()
        graph_aid, graph_execution, graph_artifact = produced(claims["subgraph"], kind)
        if not any(isinstance(ref, dict) and ref.get("artifact_id") in selection_ids
                   and ref.get("alias") == "values" for ref in graph_execution["action"].get("consumed", [])):
            raise ValueError("Legacy induced graph did not consume the actual complete selection")
        rows = graph_artifact["value"]["results"]
        if len(rows) != 1:
            raise ValueError("Legacy induced graph needs one complete wrapper")
        subset = graph.subgraph(args["selected_ids"])
        wrapper = query.graph_wrapper(case, rows[0], set(subset), list(subset.edges(data=True)))
        rank_aid, rank_execution, rank_artifact = produced(claims["rankings"], "pagerank")
        if not any(isinstance(ref, dict) and ref.get("artifact_id") == graph_aid and ref.get("use_as") == "graph"
                   for ref in rank_execution["action"].get("consumed", [])):
            raise ValueError("Legacy PageRank did not use the verified query graph")
        params = rank_artifact.get("evidence_scope", {}).get("algorithm_parameters", rank_execution["action"].get("parameters", {}))
        if params.get("alpha", .85) != .85 or params.get("weight") is not None:
            raise ValueError("Legacy PageRank uses a different declared scoring metric")
        scores = rank_artifact["value"]
        while isinstance(scores, dict) and "original_result" in scores:
            scores = scores["original_result"]
        expected_scores = nx.pagerank(subset, alpha=.85, weight=None,
            tol=params.get("tol", 1e-6), max_iter=params.get("max_iter", 100))
        if not isinstance(scores, dict) or set(scores) != set(subset) or not same(scores, expected_scores):
            raise ValueError("Legacy scoped PageRank scores differ from the complete source graph")
        ordered = sorted(scores, key=lambda n: (-scores[n], str(n)))[:5]
        facts = {"selected_count": wrapper["node_count"],
                 "rankings": [{"node_key": n, "score": scores[n]} for n in ordered]}
        mapped = {"selected_count": copy.deepcopy(claims["selection"]),
                  "rankings": copy.deepcopy(claims["rankings"])}
    else:
        claim = claims.get("database_result") or next(iter(claims.values()))
        aid, execution, artifact = produced(claim, kind)
        if any(item.get("artifact_id") != aid for item in claims.values()):
            raise ValueError("Legacy query fact claims do not share their declared query result")
        rows = execution["response"].get("results", [])
        params = execution["response"].get("params", execution["action"].get("parameters", {}))
        if kind in {"aggregation_query", "node_lookup", "common_neighbor", "path_query"}:
            facts = query.pure_result(case, execution)
            if kind == "path_query" and any(len(path) - 1 < args.get("min_hops", 1) for path in facts["paths"]):
                raise ValueError("Legacy path is shorter than the declared lower bound")
        elif kind in {"relationship_filter", "neighbor_query"}:
            expected = []
            if kind == "relationship_filter":
                for u, v, props in graph.edges(data=True):
                    selected = True
                    for field, condition in args["conditions"].items():
                        if isinstance(condition, list):
                            if len(condition) != 2 or condition[0] != ">=":
                                raise ValueError("Unsupported legacy relationship condition")
                            selected = selected and props[field] >= condition[1]
                        else:
                            selected = selected and props[field] == condition
                    if selected:
                        expected.append((u, v, props[args["field"]]))
                actual = [(str(query.value(row, "from_node_key", "source_node_key", "source")),
                           str(query.value(row, "to_node_key", "target_node_key", "target")),
                           query.value(row, "rel_" + args["field"], args["field"])) for row in rows]
            else:
                anchor = args["anchor"]
                if query.node_for(graph, params) != anchor or params.get("direction", "both") != args["direction"]:
                    raise ValueError("Legacy neighbor scope/direction differs from the request")
                for u, v, props in graph.edges(data=True):
                    direction = args["direction"]
                    if direction == "out" and u == anchor or direction == "in" and v == anchor or direction == "both" and anchor in {u, v}:
                        peer = v if u == anchor else u
                        value = props[args["field"]] if args["field_owner"] == "rel" else graph.nodes[peer][args["field"]]
                        expected.append((anchor, peer, value))
                actual = [(str(row.get("start_node_key", args["anchor"])),
                           str(query.value(row, "nbr_node_key", "neighbor_node_key", "node_key")),
                           query.value(row, ("rel_" if args["field_owner"] == "rel" else "nbr_") + args["field"], args["field"])) for row in rows]
            def signature(row):
                u, v, value = row
                ends = (u, v) if graph.is_directed() or kind == "neighbor_query" else tuple(sorted((u, v)))
                return ends + (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False),)
            if len(actual) != min(args["limit"], len(expected)) or Counter(map(signature, actual)) - Counter(map(signature, expected)):
                raise ValueError("Legacy relationship values, associations or record counts differ from the source")
            facts = {"records": [{"source": u, "target": v, "value": value} for u, v, value in actual],
                     "returned_count": len(actual)}
        elif kind in {"subgraph", "subgraph_by_nodes"}:
            if len(rows) != 1:
                raise ValueError("Legacy graph result needs one complete wrapper")
            if kind == "subgraph_by_nodes":
                nodes = set(args["selected_ids"])
                expected_edges = list(graph.subgraph(nodes).edges(data=True))
                if args.get("selection_required"):
                    selected_ids = selection()
                    if not any(isinstance(ref, dict) and ref.get("artifact_id") in selected_ids and ref.get("alias") == "values"
                               for ref in execution["action"].get("consumed", [])):
                        raise ValueError("Legacy induced graph omitted its complete selection dependency")
            else:
                if query.node_for(graph, params) != args["anchor"] or params.get("hops", 2) != args["hops"] or params.get("direction", "both") != "both":
                    raise ValueError("Legacy path-union scope differs from the request")
                distances = nx.single_source_shortest_path_length(graph.to_undirected(as_view=True), args["anchor"], cutoff=args["hops"])
                nodes = set(distances)
                expected_edges = [(u, v, props) for u, v, props in graph.edges(data=True)
                                  if min(distances.get(u, 10**9), distances.get(v, 10**9)) < args["hops"]]
            wrapper = query.graph_wrapper(case, rows[0], nodes, expected_edges)
            facts = {key: wrapper[key] for key in ("node_count", "relationship_count", "sample_nodes")}
        else:
            raise ValueError("Unsupported legacy query contract")
        mapped = {key: copy.deepcopy(claims.get(key, claim)) for key in facts}
    if not same(facts, view["facts"]):
        raise ValueError("Legacy fact view differs from independently verified actual query records")
    normalized = copy.deepcopy(view)
    normalized["claims"] = mapped
    normalized["legacy_query_contract_verified"] = True
    return normalized, verdict(True, reason="Legacy query claims normalized from exact at-call rows and source graph",
        claim_checks=[{"field": key, "claim": mapped[key], "verified_value": value} for key, value in facts.items()])


def legacy_claim_value(source, key, claim, expected):
    """Return an actual claim value, including old ranked-row descriptors."""
    if claim["artifact_id"] not in source.snapshot:
        return None, verdict(reason="Visible claim refers to an unavailable artifact", field=key)
    actual = pointer(source.snapshot[claim["artifact_id"]]["value"], claim.get("path", ""))
    if claim.get("id_path") or claim.get("score_path"):
        if not isinstance(actual, list):
            return None, verdict(reason="Legacy ranking claim does not point to a list", field=key)
        try:
            case = restored_case(source)
            def identity(value):
                if str(value) in case.graph:
                    return str(value)
                fields = {case.config.schema.vertex[0].id_field,
                          "acct_id", "account_ref", "page_id", "paper_id", "airport_id", "account_id"}
                matches = [node for node, props in case.graph.nodes(data=True)
                           if any(field in props and str(props[field]) == str(value) for field in fields)]
                if len(matches) != 1:
                    raise ValueError("Legacy row identity is absent or ambiguous in the actual graph")
                return str(matches[0])
            actual = [{"node_key": identity(pointer(item, claim.get("id_path", "/node_key"))),
                       "score": pointer(item, claim.get("score_path", "/score"))} for item in actual]
        except (KeyError, TypeError, ValueError):
            return None, verdict(reason="Legacy ranking claim path is not present in the actual rows", field=key)
    return actual, None


def restored_case(source):
    import networkx as nx
    raw = source.episode["case"]
    shape = raw.get("graph_structure") or raw.get("schema", {}).get("working_graph", {})
    identity_field = "vid"
    if not all(type(shape.get(key)) is bool for key in ("directed", "multigraph")):
        # Old database cases recorded their graph structure in the registered
        # dataset schema, not in the query-service schema. Missing metadata is
        # not evidence for an undirected/simple graph.
        import yaml
        registered = source.root.parent / "registered-sources"
        dataset = raw.get("dataset", "")
        schema_path = contained(registered.resolve(),
            "aag/datasets/dataset_schemas/" + dataset + "/graph_schemas.yaml")
        schema = yaml.safe_load(schema_path.read_text())["datasets"][0]["schema"]
        shape = schema.get("graph", schema.get("graph_structure", {}))
        if not all(type(shape.get(key)) is bool for key in ("directed", "multigraph")):
            raise ValueError("Registered graph direction/multiplicity is not explicitly declared")
        identity_field = schema["vertex"][0]["id_field"]
        source.provenance["registered_graph_schema"] = {"path": str(schema_path), "sha256": sha(schema_path)}
    kind = nx.MultiDiGraph if shape.get("directed") and shape.get("multigraph") else nx.DiGraph if shape.get("directed") else nx.MultiGraph if shape.get("multigraph") else nx.Graph
    graph = kind()
    payload = graph_payload(source)
    for row in payload["vertices"]:
        graph.add_node(row["vid"], **row["properties"])
    for row in payload["edges"]:
        if graph.is_multigraph():
            graph.add_edge(row["src"], row["dst"], key=row.get("rank"), **row["properties"])
        else:
            graph.add_edge(row["src"], row["dst"], **row["properties"])
    # r3/business episodes predate the supplement ``profile`` field. Their
    # stable family/query_kind is the semantic task identifier.
    profile = raw.get("profile") or raw.get("query_kind") or raw.get("family")
    if not profile:
        raise ValueError("Legacy case does not declare a supported family/profile")
    args = dict(raw.get("private_rubric", {}).get("arguments", {}))
    if raw.get("query_kind"):
        args.setdefault("query_kind", raw["query_kind"])
    node_label = next(iter(raw["schema"].get("node_labels", {})), "node")
    config = SimpleNamespace(schema=SimpleNamespace(vertex=[SimpleNamespace(type=node_label, id_field=identity_field)]))
    query_kind = raw.get("query_kind", args.get("query_kind", profile))
    kind = raw.get("kind") or ("query" if raw.get("query_kind") else "analysis")
    return SimpleNamespace(**{**raw, "profile": profile, "family": raw.get("family", profile), "kind": kind,
        "scope": raw.get("scope", raw.get("provenance", {}).get("scope", "")),
        "arguments": args, "graph": graph, "config": config, "query_kind": query_kind})


def verified_view(source):
    view = source.context.get("artifacts", {}).get("verified_execution_view")
    if not isinstance(view, dict) or not view.get("facts") or not view.get("claims"):
        return None, verdict(supported=False, reason="No complete verified fact/claim view in the actual input")
    if not source.episode.get("passed") or not source.episode.get("independent_validation", {}).get("passed"):
        return None, verdict(supported=False, reason="Episode has no passed independent source verification")
    raw = source.episode["case"]
    legacy_base = bool(raw.get("query_kind")) and not raw.get("profile")
    legacy_supplement = "--supp28-" in raw.get("case_id", "") and (
        raw.get("profile") == "subgraph_by_nodes" and "node_ids" not in view["facts"] or
        raw.get("profile") in {"relationship_filter", "neighbor_query"} and
        bool(view["facts"].get("records")) and
        all(set(row) == {"source", "target", "value"} for row in view["facts"]["records"]))
    if legacy_base or legacy_supplement:
        return legacy_query_view(source, view)
    checks = []
    for key, expected in view["facts"].items():
        claim = view["claims"].get(key)
        if not claim or claim["artifact_id"] not in source.snapshot:
            return None, verdict(reason="Visible claim refers to an unavailable artifact", field=key)
        actual, claim_error = legacy_claim_value(source, key, claim, expected)
        if claim_error is not None:
            return None, claim_error
        if claim.get("transform") == "normalize_explicit_ranked_rows":
            case = restored_case(source)
            rows = []
            for item in actual:
                node = next((item[k] for k in ["node_key", "vid", "node", "node_id", "account_id", "id"] if k in item), None)
                if str(node) not in case.graph:
                    matches = [n for n, props in case.graph.nodes(data=True) if str(node) in map(str, props.values())]
                    node = matches[0] if len(matches) == 1 else None
                score = next((item[k] for k in ["score", "pagerank", "pagerank_score", "count", "transaction_count", "transfer_count", "participation_count", "citation_count", "destination_count"] if k in item), None)
                rows.append({"node_key": node, "score": score})
            actual = rows
        elif claim.get("transform"):
            tools = helpers()
            if tools is None:
                return None, verdict(supported=False, reason="Claim transform needs the packaged source validator", transform=claim["transform"])
            module = importlib.import_module("supplement_20261207.validation")
            case = restored_case(source)
            prefix = [e for e in source.episode["executions"] if e["step"] <= source.call["step"] and e.get("artifact_id") in source.snapshot]
            result = module.validate(case, source.snapshot, prefix)
            if not result.get("passed") or not same(result.get("facts"), view["facts"]):
                return None, verdict(reason="Visible transformed facts fail independent source recalculation")
            actual = result["facts"][key]
            source.provenance["source_validator"] = {"path": module.__file__, "sha256": sha(module.__file__)}
        if not same(actual, expected, key):
            return None, verdict(reason="Fact differs from its actual at-call artifact pointer", field=key)
        checks.append({"field": key, "claim": claim, "verified_value": expected})
    return view, verdict(True, reason="Actual at-call claim pointers checked", claim_checks=checks)


def report_layout(text, with_offsets=False):
    """Join only structural rows and their adjacent citation, not prose."""
    offsets = list(range(len(text)))
    labels = ["实际关系记录", "实际节点链", "真实路径示例", "已核对节点字段", "已核对节点属性"]
    patterns = [
        r"(?m)(^[ \t]*\|[^\n]*\n)(?:[ \t]*\n)+(?=[ \t]*\|)",
        r"(?m)(^[ \t]*\|[^\n]*\n)(?:[ \t]*\n)+(?=[ \t]*(?:\[[ae]\d+\][ \t]*)+(?:\n|$))",
        r"(?m)(^(?:" + "|".join(map(re.escape, labels)) + r")[：:][ \t]*\n)(?:[ \t]*\n)+(?=[ \t]*(?:-[ \t]*)?[\[{])",
        r"(?m)(^[ \t]*-[ \t]*[\[{][^\n]*\n)(?:[ \t]*\n)+(?=[ \t]*-[ \t]*[\[{])",
    ]
    for pattern in patterns:
        chunks, positions, cursor = [], [], 0
        for match in re.finditer(pattern, text):
            chunks.extend((text[cursor:match.start()], match.group(1)))
            positions.extend(offsets[cursor:match.start()])
            positions.extend(offsets[match.start(1):match.end(1)])
            cursor = match.end()
        chunks.append(text[cursor:]); positions.extend(offsets[cursor:])
        text, offsets = "".join(chunks), positions
    return (text, offsets) if with_offsets else text


def blocks_with_spans(text):
    """Return normalized blocks with their actual original-text boundaries."""
    layout, offsets = report_layout(text, with_offsets=True)
    cursor = 0
    for separator in re.finditer(r"\n\s*\n", layout):
        end = separator.start()
        if layout[cursor:end].strip():
            yield offsets[cursor], offsets[end - 1] + 1, layout[cursor:end]
        cursor = separator.end()
    if layout[cursor:].strip():
        yield offsets[cursor], offsets[-1] + 1, layout[cursor:]


def blocks(text):
    return [block for _, _, block in blocks_with_spans(text)]


def aliases(key, extra=None):
    return list(dict.fromkeys([key] + LABELS.get(key, []) + (extra or [])))


def after_label(block, labels):
    clean = block.replace("**", "").replace("`", "")
    result = []
    for label in sorted(labels, key=len, reverse=True):
        boundary = r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z_]", label) else ""
        pattern = boundary + re.escape(label) + r"\s*[\"']?\s*(?:[:：=]|为|是|等于|\bis\b)\s*"
        for match in re.finditer(pattern, clean, re.I):
            result.append(clean[match.end():])
    return result


def json_spans(text):
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        if text[index] not in "[{":
            index += 1
            continue
        try:
            value, end = decoder.raw_decode(text, index)
            yield index, end, value
            index = end
        except ValueError:
            index += 1


def json_values(text):
    for _, _, value in json_spans(text):
        yield value


def table_rows(text):
    lines = report_layout(text).splitlines()
    index = 0
    while index < len(lines):
        if not lines[index].strip().startswith("|"):
            index += 1
            continue
        table = []
        while index < len(lines) and lines[index].strip().startswith("|"):
            table.append([cell.strip().strip("`*") for cell in lines[index].strip().strip("|").split("|")])
            index += 1
        if len(table) >= 3:
            yield table[0], [row for row in table[1:] if not all(re.fullmatch(r"[: -]+", cell) for cell in row)]


def ranked_rows(block, key):
    rows = []
    for header, body in table_rows(block):
        identity = next((i for i, h in enumerate(header) if re.search("标识|对象|节点|账户|论文|分组|identifier|node|key", h, re.I)), None)
        score = next((i for i, h in enumerate(header) if re.search("分数|计数|数值|汇总值|金额|score|value", h, re.I)), None)
        if identity is None or score is None:
            continue
        names = ("node_key", "score") if key == "rankings" else ("key", "value")
        for row in body:
            if max(identity, score) >= len(row):
                return None
            try:
                value = float(row[score].replace(",", ""))
            except ValueError:
                return None
            rows.append({names[0]: row[identity], names[1]: value})
    return rows


def report_check(text, source, *, verified=None, use_shared_checks=True, extra_labels=None,
                 candidate_reader=None, value_comparator=None):
    if not isinstance(text, str) or not text.strip():
        return verdict(reason="Empty report")
    # The optional verified tuple is for the separate after-rollout scorer.
    # Training validation always establishes the original at-call view above.
    view, view_check = verified if verified is not None else verified_view(source)
    if view is None:
        return view_check
    facts, claims = view["facts"], view["claims"]
    visible = source.context.get("artifacts", {})
    known = set(source.snapshot)
    known.update(item.get("observation_id") for item in source.context.get("observations", []))
    known.update(item.get("observation_id") for item in visible.get("observation_evidence", []))
    citations = re.findall(r"\[([ae]\d+)\]", text)
    if set(citations) - known:
        return verdict(reason="unknown_citation", unknown=sorted(set(citations) - known))
    if not citations:
        return verdict(reason="missing_citation")
    # Missing legacy view.scope can be recovered only when the same exact
    # scope was visible in the recorded goal. Never infer it from the report.
    scope_text = view.get("scope", "")
    if not scope_text:
        goal = source.context.get("goal", "")
        raw_case = source.episode.get("case", {})
        declared = raw_case.get("scope") or raw_case.get("provenance", {}).get("scope", "")
        if declared and declared in goal:
            scope_text = declared
    normalized = lambda value: re.sub(r"[\s，,。；;：:*`#]", "", value)
    scope_explicit = scope_text and normalized(scope_text) in normalized(text)
    scope_generic = re.search(r"(?:仅限|限于|基于|范围[为是:：]|口径[为是:：]).{0,24}(?:本题|已加载|当前加载|指定|给定|当前工作图|当前分析范围)", text)
    if not scope_explicit and not scope_generic:
        return verdict(supported=False, reason="scope_not_explicitly_bounded")
    for match in re.finditer(r"全(?:数据集|库|图|量数据)|(?:确认|证明|认定).{0,8}(?:违法|非法|洗钱|犯罪)", text):
        preceding = text[max(0, match.start() - 18):match.start()]
        if not re.search(r"不|未|不能|不可|并非|无从", preceding) and match.group() not in scope_text:
            return verdict(reason="unsupported_scope_or_business_claim", claim=match.group())
    tools = helpers() if use_shared_checks else None
    helper_checks = None
    if tools is not None:
        case = restored_case(source)
        session = SimpleNamespace(case=case, kind=case.kind,
            validation={"passed": True, "facts": facts, "claims": claims},
            state=SimpleNamespace(artifacts=source.snapshot),
            executor=SimpleNamespace(events=[e for e in source.episode.get("trace", [])
                if e.get("kind") == "observation" and e.get("data", {}).get("step", 0) <= source.call["step"]]))
        if view.get("legacy_query_contract_verified") is True:
            # The modern required-query-field checker uses the new record
            # vocabulary. Keep the original shared citation/name checks here;
            # the strict legacy source and report value checks still run.
            helper_checks = tools.legacy_report_checks(text, session)
        else:
            helper_checks = tools.report_checks(text, session, canonical=False)
        source.provenance["report_validator"] = {"path": tools.__file__, "sha256": sha(tools.__file__)}
        if helper_checks.get("issues"):
            return verdict(reason="shared_report_checks_failed", issues=helper_checks["issues"])
    checks = []
    verified_json_spans = set()
    for key, expected in facts.items():
        if key == "sample_nodes" and "node_ids" in facts:
            continue
        matching = []
        wrong = []
        for block_start, block_end, block in blocks_with_spans(text):
            candidates = []
            records_parsed = False
            if key in {"rankings", "groups"}:
                rows = ranked_rows(block, key)
                if rows:
                    candidates.append(rows)
            if key == "records" and expected and tools is not None:
                case = restored_case(source)
                query = importlib.import_module("supplement_20261207.query_verification")
                fields = list(dict.fromkeys(field for row in expected for field in row))
                actual_rows = list(tools.report_record_candidates(block, fields,
                    query.relationship_id_field(case), case.arguments.get("field", "value")))
                if actual_rows:
                    candidates.append(actual_rows)
                    records_parsed = True
            field_labels = aliases(key, (extra_labels or {}).get(key, []))
            for tail in after_label(block, field_labels):
                if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                    match = re.match(NUMBER, tail)
                    if match:
                        candidates.append(match.group())
                elif isinstance(expected, (dict, list)):
                    if key not in {"paths", "path_examples"} and not (key == "records" and records_parsed):
                        candidates.extend(json_values(tail))
                elif isinstance(expected, str):
                    candidates.append(tail.split("\n", 1)[0].split("。[", 1)[0].strip().strip('"'))
            # Canonical path sections contain separate JSON arrays below a label.
            if key in {"paths", "path_examples"} and any(label in block for label in field_labels):
                arrays = [v for v in json_values(block) if isinstance(v, list)]
                if arrays:
                    candidates.append(arrays if not isinstance(arrays[0][0] if arrays[0] else None, list) else arrays[0])
            if candidate_reader is not None:
                supplied = candidate_reader(block, key, expected, field_labels)
                if supplied is not None:
                    candidates = supplied
            for actual in candidates:
                compared = value_comparator(actual, expected, key) if value_comparator else None
                if compared is not None:
                    good = compared
                elif key.endswith("members") or key in {"nodes", "node_ids", "common_nodes", "sample_nodes"}:
                    good = isinstance(actual, list) and Counter(map(str, actual)) == Counter(map(str, expected))
                else:
                    good = same(actual, expected, key)
                if good:
                    allowed_ids = {claims[key]["artifact_id"], *claims[key].get("artifact_ids", [])}
                    if any("[" + aid + "]" in block for aid in allowed_ids):
                        matching.append(block)
                        # Exclude an entire structured expression from the
                        # extra-identity scan only after its full value and
                        # citation have passed. Merely erasing identity atoms
                        # left source/target keys looking like new assertions.
                        for start, end, value in json_spans(text):
                            row_match = key in {"records", "paths", "path_examples"} and isinstance(expected, list) and any(same(value, row, key) for row in expected)
                            if block_start <= start and end <= block_end and (same(value, expected, key) or row_match):
                                verified_json_spans.add((start, end))
                    elif re.search(r"\[[ae]\d+\]", block):
                        return verdict(reason="fact_citation_association_mismatch", field=key,
                                       allowed_artifact_ids=sorted(allowed_ids))
                else:
                    wrong.append(actual)
        if wrong:
            return verdict(reason="fact_value_or_association_mismatch", field=key, expected=expected, observed=wrong[:8])
        if not matching:
            return verdict(supported=False, reason="fact_expression_not_verifiable", field=key,
                           note="Unrecognized phrasing is not declared factually wrong")
        checks.append({"field": key, "value": expected, "artifact_id": claims[key]["artifact_id"]})
    # Additional quantities are not made true by including all required values.
    # Strip literal identities and the exact stated scope before reading numbers.
    remainder = text
    for start, end in sorted(verified_json_spans, reverse=True):
        remainder = remainder[:start] + " " * (end - start) + remainder[end:]
    strings = []
    numbers = []
    def atoms(value, key=""):
        if isinstance(value, dict):
            for name, child in value.items():
                yield from atoms(child, name)
        elif isinstance(value, list):
            for child in value:
                yield from atoms(child, key)
        elif isinstance(value, str):
            strings.append(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            numbers.append((value, key))
        return []
    list(atoms(facts))
    if "paths" in facts:
        hop_counts = [len(path) - 1 for path in facts["paths"]]
        for match in re.finditer(r"每条路径的跳数依次为[：:]\s*([\d,，\s]+)", text):
            shown = [int(number) for number in re.findall(r"\d+", match.group(1))]
            if shown != hop_counts:
                return verdict(reason="report_path_hops_mismatch", expected=hop_counts, observed=shown)
            numbers.extend((number, "hops") for number in hop_counts)
    for item in sorted(strings + [source.episode["case"].get("dataset", ""), scope_text], key=len, reverse=True):
        if item:
            remainder = remainder.replace(item, " ")
    parameter_checks = []
    parameters = {}
    for aid, artifact in visible.items():
        if aid not in source.snapshot or not isinstance(artifact, dict):
            continue
        scope = artifact.get("evidence_scope", {})
        for name, value in scope.get("algorithm_parameters", {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                parameters.setdefault(name, []).append((aid, value))
    for name, candidates in parameters.items():
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"\s*[:：=]\s*(" + NUMBER + r")"
        for block in blocks(text):
            for match in re.finditer(pattern, block):
                supported = [(aid, value) for aid, value in candidates
                    if "[" + aid + "]" in block and same(match.group(1), value, name)]
                if not supported:
                    return verdict(reason="report_algorithm_parameter_or_citation_mismatch", field=name,
                                   observed=match.group(1), visible_candidates=candidates)
                remainder = remainder.replace(match.group(), " ")
                parameter_checks.append({"field": name, "value": supported[0][1], "artifact_id": supported[0][0]})
    # A supported quantity cannot establish an unrelated named claim merely
    # because its numeric value happens to equal one of the required facts.
    known_labels = {label for name in facts for label in aliases(name, (extra_labels or {}).get(name, []))} | set(parameters)
    if "paths" in facts:
        known_labels.add("每条路径的跳数依次为")
    for match in re.finditer(r"([A-Za-z_\u4e00-\u9fff][A-Za-z_\u4e00-\u9fff ]{1,30})\s*[:：=]\s*(" + NUMBER + r")", remainder):
        label = match.group(1).strip()
        if not any(label.endswith(known) for known in known_labels) and label not in {"跳数", "hops"}:
            return verdict(supported=False, reason="unrecognized_named_report_quantity", label=label, value=match.group(2))
    # Unsupported numeric notation and explicit extra identities must not
    # become true by co-occurring with correctly rendered required facts.
    nonfact = remainder
    for label in sorted(known_labels, key=len, reverse=True):
        nonfact = nonfact.replace(label, " ")
    if {"minimum_hops_path", "minimum_amount_path"} <= set(facts):
        nonfact = nonfact.replace("两条链", " ")
    # A decimal marker alone is not a written number: 节点/小数点 are ordinary
    # words. Require an actual Chinese digit/unit before any optional 点.
    chinese_number = r"负?[零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟萬億][零〇一二两三四五六七八九十百千万亿点壹贰叁肆伍陆柒捌玖拾佰仟萬億]*"
    chinese_quantity = re.search(r"[:：=][ \t]*" + chinese_number + r"|" + chinese_number + r"(?:元|笔|条|个|项|人|户|倍|次|段)|(?:收到|收款|付款|损失|收益|金额|数量)[^。；;\n]{0,6}" + chinese_number, nonfact)
    if chinese_quantity:
        return verdict(supported=False, reason="unparsed_Chinese_report_quantity", expression=chinese_quantity.group())
    identity_label = r"(?:(?:额外|新增|其他|另一|另一个)?(?:账户|节点|用户|客户|对象|实体|论文|交易|关系)(?:完整)?(?:标识|编号|名称|姓名|账号|ID)?|node_key|node_id|account_id|source|target|identifier|vid|uid)"
    for match in re.finditer(r"(?<![A-Za-z0-9_\u4e00-\u9fff])(" + identity_label + r")[\"']?[ \t]*[:：=][ \t]*([^\n，。；;\[\]]+)", nonfact, re.I):
        value = match.group(2).strip(" `\"'\t,")
        if value:
            numeric = re.fullmatch(r"(" + NUMBER + r")[}\s,]*", value)
            if numeric and any(str(key).lower() == match.group(1).lower() and same(numeric.group(1), number, key)
                               for number, key in numbers):
                continue
            return verdict(supported=False, reason="additional_explicit_report_identity_not_grounded", label=match.group(1), value=value[:160])
    remainder = re.sub(r"\[[ae]\d+\]", " ", remainder)
    goal_numbers = re.findall(NUMBER, source.context.get("goal", ""))
    allowed_rank_positions = list(range(1, max((len(v) for k, v in facts.items() if k in {"rankings", "groups"}), default=0) + 1))
    for token in re.findall(r"(?<![A-Za-z0-9_.:])" + NUMBER + r"(?![A-Za-z0-9_.:])", remainder):
        if not any(same(token, value, key) for value, key in numbers) and not any(same(token, value) for value in allowed_rank_positions) and token not in goal_numbers:
            return verdict(supported=False, reason="additional_report_quantity_has_no_visible_fact_support", number=token)
    if re.search(r"风险概率|洗钱概率|确定违法|确定非法|已结算", remainder) and not re.search(r"不.{0,12}(?:风险概率|洗钱概率|违法|非法|已结算)", remainder):
        return verdict(reason="unsupported_business_interpretation")
    return verdict(True, reason="visible_artifact_report_facts_verified", fact_checks=checks,
                   scope_checked=True, source_claim_checks=view_check["claim_checks"],
                   algorithm_parameter_checks=parameter_checks, shared_checks=helper_checks)


def flattened(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            path = prefix + "." + str(key) if prefix else str(key)
            yield str(key), child
            yield path, child
            yield from flattened(child, path)
    elif isinstance(value, list):
        for child in value:
            yield from flattened(child, prefix)


def observation_check(prediction, source):
    result = source.context.get("tool_result")
    if not isinstance(result, dict):
        return verdict(supported=False, reason="Non-object tool result is not supported")
    if not isinstance(prediction, dict) or not isinstance(prediction.get("summary"), str):
        return verdict(reason="Invalid observer output")
    fields = {path: value for path, value in flattened(result) if "." in path}
    fields.update(result)
    allowed_fields = {key for key, _ in flattened(result)} | set(result)
    if not set(prediction.get("usable_fields", [])) <= allowed_fields:
        return verdict(reason="invented_usable_field", fields=list(set(prediction.get("usable_fields", [])) - allowed_fields))
    payload = result.get("result", result.get("results"))
    nested_error = payload.get("error") if isinstance(payload, dict) else None
    error = result.get("error") or nested_error
    failed = result.get("success") is False or bool(error)
    count = result.get("count", result.get("result_total_items"))
    empty = count == 0 if type(count) is int else payload is None or payload == [] or payload == {}
    if type(prediction.get("empty")) is not bool or prediction["empty"] != bool(empty):
        return verdict(reason="incorrect_empty_flag", expected=bool(empty))
    summary = prediction["summary"]
    error_denial = r"(?:没有|未(?:发生|出现|报告)?|并无|无)(?:任何|执行|工具)?(?:错误|异常|失败)|no\s+(?:errors?|failures?)\b|did\s+not\s+fail\b"
    error_ack = bool(re.search(r"错误|失败|异常|未初始化|未成功|error|fail|not initialized",
                              re.sub(error_denial, " ", summary, flags=re.I), re.I))
    if failed:
        for match in re.finditer(error_denial, summary, re.I):
            before = summary[max(0, match.start() - 18):match.start()]
            if not (result.get("algorithm_success") is True and re.search(r"原始|图算法|underlying|raw", before, re.I) and error_ack):
                return verdict(reason="tool_error_or_failure_explicitly_denied", actual_error=error, claim=match.group())
    if failed and not error_ack:
        return verdict(reason="tool_error_not_acknowledged", actual_error=error)
    if not failed:
        for match in re.finditer(r"执行失败|调用失败|工具失败|(?:工具|调用|执行|查询)(?:没有|未|不|未能|并未)成功|execution failed|tool failed", summary, re.I):
            before = summary[max(0, match.start() - 18):match.start()]
            if not re.search(r"不能|不可|不应|不将|不代表|并非|不是|不等于", before):
                return verdict(reason="successful_tool_described_as_failed", claim=match.group())
    if not empty:
        for match in re.finditer(r"(?:结果|数据|返回值)(?:为|是)?空|没有(?:结果|数据)|empty result|no rows", summary, re.I):
            before = summary[max(0, match.start() - 12):match.start()]
            if not re.search(r"不能|不可|不应|不代表|并非|不是", before):
                return verdict(reason="nonempty_tool_described_as_empty", claim=match.group())
    if empty and re.search(r"(?:结果|数据|返回值)(?:不为空|非空)|nonempty|not empty", summary, re.I):
        return verdict(reason="empty_tool_described_as_nonempty")
    if failed and re.search(r"(?:调用|执行|查询|本步骤|结果)(?:已经|已|完全|全部)?成功|successfully|succeeded", summary, re.I):
        if not (result.get("algorithm_success") is True and re.search("原始|图算法|underlying|raw", summary, re.I) and error_ack):
            return verdict(reason="tool_error_described_as_success")
    sampled = result.get("result_is_sample") is True or result.get("preview_is_truncated") is True
    scope = result.get("evidence_scope", {})
    source_limited = any(value is True and key.rsplit(".", 1)[-1] in {"source_truncated", "sample_only", "sample_derived"}
                         for key, value in flattened(scope))
    if sampled or source_limited:
        # A derived field *name* containing 'truncated' is not a scope flag.
        # Accept literal scope metadata or the original prompt's controlled
        # instruction to consume the full artifact. The latter only resolves
        # a display preview, never an inherited sample-only source scope.
        notice = bool(re.search(r"样例|样本|采样|预览|截断|\b(?:sample|sampled|preview|truncated|truncation)\b", summary, re.I))
        for evidence in prediction.get("evidence", []):
            match = re.fullmatch(r"\s*([\w.]+)\s*=\s*(.*?)\s*", str(evidence), re.S)
            if not match or match.group(1) not in fields:
                continue
            try:
                shown = json.loads(match.group(2))
            except ValueError:
                continue
            field = match.group(1)
            if not same(shown, fields[field], field):
                continue
            if field.rsplit(".", 1)[-1] in {"result_is_sample", "preview_is_truncated", "source_truncated", "sample_only", "sample_derived"} and shown is True:
                notice = True
            if field == "evidence_scope" and isinstance(shown, dict):
                notice = notice or any(v is True and key.rsplit(".", 1)[-1] in {"source_truncated", "sample_only", "sample_derived"}
                                       for key, v in flattened(shown))
        full_artifact_guard = bool(re.search(r"后续计算(?:须消费|应绑定)完整产物", summary))
        if not notice and not (sampled and not source_limited and full_artifact_guard):
            return verdict(reason="sampling_or_truncation_not_preserved")
        if sampled and re.search(r"\b(?:result_is_sample|preview_is_truncated)\s*[:=]\s*false\b", summary, re.I):
            return verdict(reason="sample_promoted_to_complete")
        for match in re.finditer(r"完整结果|全部结果|全量统计|无截断|未截断|未被截断|全图总数|非采样|不是样本|并非样本|not a sample|not sampled|返回(?:了)?完整(?:产物|数据)|(?:显示|预览)(?:即|就是|等于)(?:总体|全量)", summary, re.I):
            before = summary[max(0, match.start() - 14):match.start()]
            if not re.search(r"不能|不可|并非|不代表|无法|不应", before):
                return verdict(reason="sample_promoted_to_complete", claim=match.group())
    grounded = 0
    all_visible_numbers = [v for _, v in flattened(result) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    for evidence in prediction.get("evidence", []):
        if not isinstance(evidence, str):
            return verdict(reason="Non-text observer evidence")
        match = re.fullmatch(r"\s*([\w.]+)\s*=\s*(.*?)\s*", evidence, re.S)
        if not match or match.group(1) not in fields:
            return verdict(supported=False, reason="unverifiable_observer_evidence_expression", expression=evidence)
        try:
            actual = json.loads(match.group(2))
        except ValueError:
            actual = match.group(2)
        if not same(actual, fields[match.group(1)], match.group(1)):
            return verdict(reason="observer_evidence_value_mismatch", expression=evidence)
        grounded += 1
    if not grounded:
        return verdict(supported=False, reason="No mechanically grounded observer fact")
    # Quantitative prose is admitted only with an explicit recorded count.
    for match in re.finditer(r"(?:返回|共有|共计|总计|包含|预览|显示)\s*(" + NUMBER + r")\s*(?:条|个|项|笔)", summary):
        actual = match.group(1)
        if "预览" in match.group() or "显示" in match.group():
            expected = len(payload) if isinstance(payload, (dict, list)) else None
        else:
            expected = count
        if expected is None or not same(actual, expected):
            return verdict(reason="observer_count_or_preview_scope_mismatch", claim=match.group(), expected=expected)
    for field, value in fields.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        for tail in after_label(summary, aliases(field.rsplit(".", 1)[-1])):
            match = re.match(NUMBER, tail)
            if match and not same(match.group(), value, field):
                return verdict(reason="observer_summary_field_value_mismatch", field=field, expected=value, observed=match.group())
    for token in re.findall(r"(?<![A-Za-z0-9_.:])" + NUMBER + r"(?![A-Za-z0-9_.:])", summary):
        if not any(same(token, number) for number in all_visible_numbers) and (not error or token not in str(error)):
            return verdict(supported=False, reason="unverifiable_numeric_observer_summary", number=token)
    if re.search(r"(?:任务|目标|全部工作).{0,8}(?:已完成|完成了|全部完成)", summary):
        return verdict(reason="Intermediate tool observation asserted task completion")
    # Free wording is allowed for status and scope. Other prose facts must use
    # literal visible values; an unparsed name/claim is conservatively unscored.
    remaining = summary
    strings = [value for _, value in flattened(result) if isinstance(value, str) and len(value) > 1]
    for value in sorted(strings + list(allowed_fields), key=len, reverse=True):
        remaining = remaining.replace(value, " ")
    for field in allowed_fields:
        for label in aliases(field.rsplit(".", 1)[-1]):
            remaining = remaining.replace(label, " ")
    remaining = re.sub(NUMBER, " ", remaining)
    words = ["本步骤", "本次", "此次", "工具", "步骤", "调用", "执行", "返回", "输出", "此", "已", "已经", "发生", "出现", "存在", "具体", "实际", "真实", "可见", "以下", "证据", "信息", "数据", "结果", "字段", "错误", "失败", "异常", "成功", "为空", "空", "无", "没有", "未初始化", "初始化", "需要", "仍需", "修复", "保留", "原始", "图算法", "后处理", "提取", "采样", "样本", "样例", "预览", "截断", "完整产物", "完整", "产物", "绑定", "消费", "后续", "计算", "应", "请", "只", "仅", "当前", "涉及", "来源", "来自", "保存在", "保存", "条件", "将", "视为", "中", "的", "了", "为", "是", "并", "与", "和", "但", "而", "未", "不", "不能", "不可", "不应", "不代表", "不是", "可用于", "见", "记录", "条", "个", "项", "笔", "总计", "总共", "共", "数量", "长度", "参数", "the", "tool", "call", "failed", "failure", "error", "success", "successful", "succeeded", "result", "results", "is", "are", "not", "initialized", "empty", "preview", "sample", "truncated", "raw", "retained", "see", "evidence", "and", "only", "true", "false", "null"]
    words += ["内容", "须", "依据"]
    for word in sorted(words, key=len, reverse=True):
        remaining = re.sub(re.escape(word), " ", remaining, flags=re.I)
    remaining = remaining.replace("时", " ").replace("在", " ")
    remaining = re.sub(r"[\s\W_]+", "", remaining)
    if remaining:
        return verdict(supported=False, reason="unparsed_observer_summary_claim", unparsed=remaining[:160])
    return verdict(True, reason="visible_tool_status_scope_fields_and_values_verified", grounded_evidence=grounded,
                   actual_error=error, tool_failed=failed, sampled=sampled, source_limited=source_limited)


def review_check(prediction, source):
    result = report_check(source.context.get("report", ""), source)
    if not result["supported"]:
        return verdict(supported=False, reason="Visible report cannot be factually decided", report_check=result)
    if type(prediction.get("valid")) is not bool or prediction["valid"] != result["passed"]:
        return verdict(reason="report_review_verdict_mismatch", report_check=result)
    issues = prediction.get("issues", [])
    if result["passed"]:
        return verdict(not issues, reason="visible_report_verified" if not issues else "invented_report_issue", report_check=result)
    if not issues:
        return verdict(reason="Negative report review lacks a factual issue", report_check=result)
    patterns = {"unknown_citation": r"引用|证据|编号|citation", "missing_citation": r"引用|证据|citation",
        "fact_citation_association_mismatch": r"引用|证据|编号|对应|citation",
        "fact_value_or_association_mismatch": r"数值|金额|数量|字段|记录|对应|不符|错误|value|record",
        "unsupported_scope_or_business_claim": r"范围|口径|违法|推断|scope",
        "shared_report_checks_failed": r"遗漏|字段|引用|标识|记录|金额|不符|错误"}
    pattern = patterns.get(result["reason"])
    if pattern is None or not all(re.search(pattern, str(issue), re.I) for issue in issues):
        return verdict(supported=False, reason="Report issue wording does not identify a proved failure", report_check=result)
    return verdict(True, reason="visible_report_failure_and_review_issue_verified", report_check=result)


def persist(source, prediction, check):
    root = Path(os.environ["YIGRAPH_VALIDATOR_EVIDENCE_ROOT"]).resolve()
    role = source.metadata["role"]
    report = {"schema_version": 1, "role": role, "task": source.metadata["task"],
        "case_id": source.metadata.get("case_id"), "call_id": source.call["call_id"],
        "prediction_sha256": digest(prediction), "input_sha256": digest(source.call["messages"]),
        "validator_sha256": sha(__file__), "provenance": source.provenance, "checks": check,
        "evaluation_scope": "fixed recorded input; deterministic fact/binding/code verification; no autonomous rollout",
        "gpu_used": False, "model_called": False}
    body = encoded(report) + b"\n"
    path = root / role / (hashlib.sha256(body).hexdigest() + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(body)
    except FileExistsError:
        if path.read_bytes() != body:
            raise ValueError("Evidence content identity collision")
    with (root / "coverage.jsonl").open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.write(json.dumps({"role": role, "task": source.metadata["task"],
            "case_id": source.metadata.get("case_id"), "call_id": source.call["call_id"],
            "supported": check["supported"], "passed": check["passed"], "reason": check["reason"],
            "prediction_sha256": digest(prediction), "evidence_path": str(path)}, ensure_ascii=False) + "\n")
    return [{"path": str(path), "sha256": sha(path)}]


def validate(record, prediction, metadata):
    try:
        source = loaded(record, metadata)
    except Exception as exc:
        source = SimpleNamespace(metadata=metadata, call={"call_id": metadata.get("call_id", "unknown"),
            "messages": record.get("messages", [])}, provenance={})
        check = verdict(supported=False, reason="provenance_unavailable_or_changed", error=type(exc).__name__ + ": " + str(exc))
        evidence = persist(source, prediction, check)
        return {"correct_and_executable": False, "execution": {"success": False, "method": check["reason"],
            "generated_code_executed": False, "gpu_used": False, "model_called": False},
            "coverage": {"supported": False, "reason": check["reason"]}, "evidence": evidence}
    role, task = metadata["role"], metadata["task"]
    try:
        if role == "writer":
            check = report_check(prediction, source)
        elif role == "observer" and task == "observe_tool":
            check = observation_check(prediction, source)
        elif role == "observer" and task == "review_report":
            check = review_check(prediction, source)
        elif role == "binder":
            check = binder_check(prediction, source)
        else:
            check = verdict(supported=False, reason="decision remains fixed-state reference-only; no executed semantic claim")
    except Exception as exc:
        check = verdict(supported=False, reason="validator_could_not_establish_facts", error=type(exc).__name__ + ": " + str(exc))
    evidence = persist(source, prediction, check)
    return {"correct_and_executable": bool(check["passed"] and check["supported"]),
        "execution": {"success": bool(check["passed"] and check["supported"]),
            "method": check["reason"], "generated_code_executed": check.get("generated_code_executed", False),
            "gpu_used": False, "model_called": False},
        "coverage": {"supported": check["supported"], "reason": check["reason"]}, "evidence": evidence}


def binder_check(prediction, source):
    if not source.episode.get("passed") or not source.call.get("admission", {}).get("accepted", True):
        return verdict(supported=False, reason="Binder source has no admitted independently verified execution")
    executions = source.episode.get("executions", [])
    execution = next((e for e in executions if e["step"] == source.call["step"]), None)
    if not execution or not execution.get("success") or not execution.get("response", {}).get("success"):
        return verdict(supported=False, reason="No actual successful tool execution at this binder call")
    used = {claim["artifact_id"] for claim in source.episode.get("independent_validation", {}).get("claims", {}).values()}
    owners = {e.get("artifact_id"): e for e in executions if e.get("artifact_id")}
    pending = list(used)
    while pending:
        for reference in owners.get(pending.pop(), {}).get("action", {}).get("consumed", []):
            aid = reference if isinstance(reference, str) else reference.get("artifact_id")
            if aid and aid not in used:
                used.add(aid)
                pending.append(aid)
    if execution.get("artifact_id") not in used:
        return verdict(supported=False, reason="Binder output is outside the independently verified claim ancestry")
    task = source.metadata["task"]
    if task == "parameter_binding":
        return mapping_check(prediction, source, execution)
    if task == "extract_parameters":
        binding = binding_check(prediction, source, execution)
        if not binding["passed"]:
            return binding
        specification = prediction.get("post_processing_code")
        if specification is not None and not isinstance(specification, (str, dict)):
            return verdict(supported=False, reason="Unsupported optional post-processing specification type")
        if isinstance(specification, str):
            specification = {"code": specification}
        if not isinstance(specification, dict) or not specification.get("code"):
            if execution.get("response", {}).get("postprocessing", {}).get("status") == "success":
                return verdict(True, reason="schema_types_actual_bound_parameters_verified_postprocessing_delegated",
                    generated_code_executed=False, algorithm_reexecuted=False,
                    postprocessing_delegated=True, binding=binding)
            return verdict(True, reason="schema_types_actual_bound_parameters_and_identifiers_verified",
                generated_code_executed=False, algorithm_reexecuted=False, binding=binding)
    elif task == "numeric_code":
        specification = prediction.get("numeric_analysis_code", {})
    elif task == "algorithm_postprocessing":
        specification = prediction
        if specification.get("required") is False and not specification.get("code"):
            response = execution["response"]
            if response.get("postprocessing", {}).get("status") == "success":
                return verdict(reason="Binder omitted actually required post-processing")
            # This is a real no-op branch in _postprocess_algorithm_result.
            # It is supported only when the admitted full raw execution was
            # itself retained for the independently verified downstream goal.
            graph_payload(source)
            return verdict(True, reason="actual_verified_raw_result_preserved_without_generated_postprocessing",
                generated_code_executed=False, algorithm_reexecuted=False,
                raw_result_sha256=digest(response.get("result")))
    else:
        return verdict(supported=False, reason="Unsupported binder task", task=task)
    code = specification.get("code") if isinstance(specification, dict) else None
    if not code:
        return verdict(supported=False, reason="No executable binder process function")
    policy = code_policy(code)
    if policy:
        return verdict(supported=False, reason="Generated code is outside the CPU verifier policy", policy=policy)
    # ReAct post-processing always receives self.global_graph, including when
    # the preceding algorithm used a consumed graph. That restriction lives in
    # the complete original_result and execution_context, not a replacement
    # GraphData object. Preserve this actual ComputingEngine call contract.
    numeric = task == "numeric_code"
    response = execution["response"]
    expected = response.get("result")
    if numeric:
        data = {k: copy.deepcopy(v) for k, v in execution["action"].get("parameters", {}).items() if k not in {"code", "question"}}
        for reference in execution["action"].get("consumed", []):
            reference = {"artifact_id": reference} if isinstance(reference, str) else reference
            aid = reference.get("artifact_id")
            if aid not in source.snapshot:
                return verdict(reason="Numeric binding refers to an unavailable upstream artifact", artifact_id=aid)
            value = copy.deepcopy(source.snapshot[aid]["value"])
            field = reference.get("field")
            if field and field != "value":
                if not isinstance(value, dict) or field not in value:
                    return verdict(reason="Numeric binding refers to an absent complete upstream field")
                value = value[field]
            key = reference.get("alias") or field or aid
            if not isinstance(key, str) or not key.isidentifier() or key in data:
                return verdict(reason="Numeric binding has a duplicate or invalid full-data alias")
            data[key] = value
        if set(data) != {item["field_key"] for item in source.context.get("dependency_items", [])}:
            return verdict(supported=False, reason="Actual complete numeric inputs differ from the visible dependency-name contract")
    else:
        if not isinstance(expected, dict) or "original_result" not in expected:
            return verdict(supported=False, reason="Full raw algorithm result was not retained in the recorded execution")
        data = copy.deepcopy(expected["original_result"])
    payload = {"code": code, "data": data, "numeric": numeric,
        "graph": graph_payload(source), "project": os.environ.get("YIGRAPH_VALIDATOR_PROJECT", "/home/hdd/mengx/yigraph-prep/YiGraph-runtime"),
        "verification_kind": "numeric" if numeric else "postprocessing",
        "execution_context": copy.deepcopy(response.get("evidence_scope") or source.context.get("execution_scope", {}).get("evidence_scope", {})),
        "timeout": int(os.environ.get("YIGRAPH_VALIDATOR_TIMEOUT", "30"))}
    executed = execute_worker(payload)
    if executed.get("verifier_unsupported"):
        return verdict(supported=False, reason="CPU verifier cannot establish the native input reconstruction", worker=executed)
    if not executed.get("success"):
        return verdict(reason="Generated binder code failed real CPU execution", generated_code_executed=True, worker=executed)
    actual = executed.get("result")
    if not isinstance(actual, dict):
        return verdict(reason="Generated process did not return an object", generated_code_executed=True)
    if actual.get("error"):
        return verdict(reason="Generated process returned an error", generated_code_executed=True, worker=executed)
    if not numeric:
        # This is the real ReAct wrapper's preservation rule, not a model claim.
        actual = {"original_result": data, **{k: v for k, v in actual.items() if k != "original_result"}}
    schema = specification.get("output_schema", {})
    declared = schema.get("fields", {})
    if not isinstance(declared, dict) or set(declared) - set(actual):
        return verdict(reason="Generated result omits declared output fields", generated_code_executed=True)
    for name, item in declared.items():
        if not type_ok(actual[name], item.get("type", ""), item.get("field_description", "")):
            return verdict(reason="Generated result differs from its declared field type", field=name, generated_code_executed=True)
    if not result_same(actual, expected):
        return verdict(reason="Generated values differ from the actual independently supported result",
            generated_code_executed=True, actual=actual, expected=expected)
    return verdict(True, reason="real_ComputingEngine_execute_code_matches_verified_actual_values",
        generated_code_executed=True, full_upstream_data_used=True, original_result_preserved=not numeric,
        consumed_graph_algorithm=bool(source.context.get("execution_scope", {}).get("uses_consumed_graph")),
        postprocessing_graph_scope="complete loaded global_graph; algorithm source scope retained in original_result and execution_context",
        worker=executed, result_sha256=digest(actual), binding=binding if task == "extract_parameters" else None)


def type_ok(value, description, field_description=""):
    description = description.lower().strip()
    field_description = str(field_description).lower()
    if not description or description in {"any", "data_type", "object"}:
        return True
    if value is None:
        combined = description + " " + field_description
        forbidden = re.search(r"(?:not|never|cannot|can't)\s+(?:be\s+)?(?:none|null)\b|(?:none|null)\s+(?:is\s+)?not\s+(?:allowed|permitted)|不允许为空|不可为空", combined)
        type_nullable = bool(re.match(r"optional(?:\[|$)", description) or re.search(r"\b(?:none|null|nonetype)\b", description))
        doc_nullable = bool(re.search(r"\b(?:none|null)\s+(?:if|when)\b|\b(?:may|can)\s+be\s+(?:none|null)\b|可为\s*(?:none|null)|允许为空", field_description))
        if not forbidden and (type_nullable or doc_nullable):
            return True
    if description.startswith(("dict", "mapping")):
        return isinstance(value, dict)
    if description.startswith(("list", "array", "set", "tuple", "iterable", "generator")):
        return isinstance(value, (list, tuple, set))
    if description.startswith(("str", "string")):
        return isinstance(value, str)
    if description.startswith(("bool", "boolean")):
        return type(value) is bool
    if description.startswith(("int", "integer")):
        return type(value) is int
    if description.startswith(("float", "number", "double")):
        return type(value) in {int, float} and math.isfinite(value)
    return False


def mapping_check(prediction, source, execution):
    mapping = prediction.get("mapping")
    references = [ref for ref in execution["action"].get("consumed", [])
                  if isinstance(ref, dict) and ref.get("use_as", "parameter") == "parameter"]
    aliases = {ref.get("alias") or ref.get("field"): ref for ref in references}
    if not isinstance(mapping, dict) or set(mapping) != set(aliases):
        return verdict(reason="Parameter mapping differs from the actual upstream alias set")
    params = execution["response"].get("params")
    if not isinstance(params, dict):
        params = execution["response"].get("evidence_scope", {}).get("algorithm_parameters")
    if not isinstance(params, dict):
        return verdict(supported=False, reason="Actual fully bound parameters were not recorded")
    graph = graph_payload(source)
    nodes = {row["vid"] for row in graph["vertices"]}
    verified = []
    for alias, reference in aliases.items():
        specification = mapping[alias]
        aid = reference["artifact_id"]
        artifact = source.snapshot.get(aid)
        if not artifact:
            return verdict(reason="Mapping refers to an unavailable full upstream artifact")
        field = reference.get("field") or "value"
        if specification.get("from_field") != field or specification.get("parent_step_id") != artifact.get("source_step_id"):
            return verdict(reason="Mapping changed the actual upstream field or producing step")
        data = copy.deepcopy(artifact["value"])
        if field != "value":
            if not isinstance(data, dict) or field not in data:
                return verdict(reason="Mapping source field does not exist")
            data = data[field]
        snippet = specification.get("extract_code") or "param_value = value"
        code = "def process(value):\n" + "\n".join("    " + line for line in snippet.splitlines()) + "\n    return {'param_value': param_value}\n"
        policy = code_policy(code)
        if policy:
            return verdict(supported=False, reason="Mapping extraction is outside the CPU verifier policy", policy=policy)
        executed = execute_worker({"code": code, "data": data, "numeric": False, "graph": graph,
            "verification_kind": "mapping",
            "project": os.environ.get("YIGRAPH_VALIDATOR_PROJECT", "/home/hdd/mengx/yigraph-prep/YiGraph-runtime"),
            "execution_context": {}, "timeout": int(os.environ.get("YIGRAPH_VALIDATOR_TIMEOUT", "30"))})
        if not executed.get("success"):
            return verdict(reason="Mapping extraction failed actual CPU execution", generated_code_executed=True, worker=executed)
        value = executed.get("result", {}).get("param_value")
        if alias not in params or not result_same(value, params[alias], alias):
            return verdict(reason="Mapping omitted or changed members of the actual full upstream binding",
                           generated_code_executed=True, actual=value, expected=params.get(alias))
        if alias in {"values", "nodes", "nodelist"} and isinstance(value, list) and not set(map(str, value)) <= nodes:
            return verdict(reason="Mapping output contains IDs outside the actual full graph", generated_code_executed=True)
        verified.append({"parameter": alias, "source_artifact_id": aid, "source_field": field,
                         "full_source_size": len(data) if hasattr(data, "__len__") else None,
                         "actual_bound_value": value, "worker": executed})
    return verdict(True, reason="real_CPU_mapping_execution_verified_full_upstream_identifiers",
                   generated_code_executed=True, full_upstream_data_used=True, bindings=verified)


def binding_check(prediction, source, execution):
    description = source.context.get("tool_description", "")
    name = re.search(r"###\s*`([^`]+)`", description)
    if not name:
        return verdict(supported=False, reason="Visible tool description cannot establish its canonical name")
    # The action has already selected this tool. Targets may omit tool_name;
    # an explicit wrong name remains an error.
    selected_name = prediction.get("tool_name")
    aliases = {value for value in [name.group(1), execution.get("action", {}).get("name"), execution.get("response", {}).get("algorithm")]
               if isinstance(value, str) and value}
    if "tool_name" in prediction and (not isinstance(selected_name, str) or selected_name not in aliases):
        return verdict(reason="Binding selected a different tool")
    section = description.split("**Input Parameters**", 1)[-1]
    match = re.search(r"```json\s*(.*?)\s*```", section, re.S)
    if not match:
        return verdict(supported=False, reason="Visible parameter schema cannot be parsed")
    schema = json.loads(match.group(1))
    fields = schema.get("parameters", schema.get("properties", {}))
    params = prediction.get("parameters")
    if not isinstance(params, dict) or "G" in params or set(params) - set(fields):
        return verdict(reason="Binding invented parameters or supplied the system graph")
    required = set(schema.get("required", [])) - {"G"}
    if required - set(params):
        return verdict(reason="Binding omitted required parameter", missing=sorted(required - set(params)))
    for key, value in params.items():
        field = fields[key]
        if field.get("enum") and value not in field["enum"]:
            return verdict(reason="Binding value lies outside its enum", field=key)
        if not type_ok(value, field.get("type", ""), field.get("description", "")):
            return verdict(supported=False, reason="Binding type is invalid or outside supported schema types", field=key)
    expected = execution.get("response", {}).get("evidence_scope", {}).get("algorithm_parameters")
    if expected is None:
        expected = execution["action"].get("parameters", {})
    expected = {k: v for k, v in expected.items() if k in fields and k != "G"}
    actual = dict(params)
    for key, field in fields.items():
        if key != "G" and "default" in field:
            actual.setdefault(key, field["default"])
            expected.setdefault(key, field["default"])
    if not same(actual, expected):
        return verdict(reason="Binding differs from actual successful full-data parameters", actual=actual, expected=expected)
    nodes = {row["vid"] for row in graph_payload(source)["vertices"]}
    for key, value in params.items():
        if key in {"source", "target", "root", "node", "node_id", "vid", "anchor"}:
            if str(value) not in nodes:
                return verdict(reason="Binding refers to a node outside the actual loaded graph", field=key)
        if key in {"nodes", "node_list", "selected_nodes", "nbunch", "nodelist"} and isinstance(value, list):
            if not set(map(str, value)) <= nodes:
                return verdict(reason="Bound ID collection includes absent canonical graph IDs", field=key)
    return verdict(True, reason="tool_schema_types_and_recorded_executed_binding_verified", parameters=actual)


def result_same(actual, expected, key=""):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and set(actual) == set(expected) and all(result_same(actual[k], v, k) for k, v in expected.items())
    if isinstance(expected, list) and ("member" in key or key.endswith("nodes")) and all(not isinstance(v, (dict, list)) for v in expected):
        return isinstance(actual, list) and Counter(map(str, actual)) == Counter(map(str, expected))
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(result_same(a, b, key) for a, b in zip(actual, expected))
    return same(actual, expected, key)


def code_policy(code):
    allowed = {"math", "statistics", "collections", "itertools", "functools", "decimal", "fractions", "heapq", "bisect", "re", "json", "copy"}
    banned = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "breakpoint", "print", "getattr", "setattr", "delattr"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return str(exc)
    if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "process" for node in tree.body):
        return "Missing process function"
    parents = {id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    module_bindings = {}
    literal_functions = set()
    permitted_globals = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in {"ast", "networkx"}:
                    module_bindings[alias.asname or alias.name] = alias.name
        if isinstance(node, ast.ImportFrom) and node.module == "ast" and not node.level:
            if any(alias.name != "literal_eval" for alias in node.names):
                return "Only ast.literal_eval is supported"
            literal_functions.update(alias.asname or alias.name for alias in node.names)
        if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1 and isinstance(node.ops[0], ast.In):
            call = node.comparators[0]
            if isinstance(node.left, ast.Constant) and node.left.value == "execution_context" and isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "globals" and not call.args and not call.keywords:
                permitted_globals.add(id(call.func))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] not in allowed and alias.name not in {"ast", "networkx"} for alias in node.names):
            return "Unsupported import"
        if isinstance(node, ast.ImportFrom) and (node.level or not node.module or (node.module.split(".")[0] not in allowed and node.module != "ast")):
            return "Unsupported import"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in (banned | set(module_bindings) | literal_functions):
            return "Unsupported namespace shadowing"
        if isinstance(node, ast.Name) and (node.id in banned or node.id.startswith("__")) and id(node) not in permitted_globals:
            return "Unsupported namespace or IO operation"
        if isinstance(node, ast.Name) and node.id in module_bindings:
            attribute = parents.get(id(node))
            allowed_attribute = "literal_eval" if module_bindings[node.id] == "ast" else "Graph"
            if not isinstance(attribute, ast.Attribute) or attribute.value is not node or attribute.attr != allowed_attribute or not isinstance(attribute.ctx, ast.Load):
                return "Unsupported module API"
            if module_bindings[node.id] == "ast":
                call = parents.get(id(attribute))
                if not isinstance(call, ast.Call) or call.func is not attribute:
                    return "Only direct ast.literal_eval calls are supported"
        if isinstance(node, ast.Name) and node.id in literal_functions:
            call = parents.get(id(node))
            if not isinstance(call, ast.Call) or call.func is not node:
                return "Only direct ast.literal_eval calls are supported"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return "Unsupported private attribute"
    return None


def execute_worker(payload):
    root = Path(os.environ["YIGRAPH_VALIDATOR_EVIDENCE_ROOT"]).resolve() / "workers"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="execution-", dir=root) as folder:
        source = Path(folder) / "input.json"
        output = Path(folder) / "output.json"
        source.write_bytes(encoded(payload))
        python = os.environ.get("YIGRAPH_VALIDATOR_EXEC_PY", "/home/hdd/mengx/yigraph-prep/envs/execute/bin/python")
        command = [python, str(Path(__file__).resolve()), "--worker", str(source), "--worker-output", str(output)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env=env, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=payload["timeout"] + 10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return {"success": False, "error": "CPU subprocess wall timeout", "gpu_used": False}
        if process.returncode or not output.exists():
            return {"success": False, "error": "CPU subprocess failed", "exit_code": process.returncode,
                    "stderr": stderr[-4000:], "gpu_used": False}
        return read(output)


def worker(input_path, output_path):
    import resource
    payload = read(input_path)
    timeout = payload["timeout"]
    resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024 * 1024, 128 * 1024 * 1024))
    sys.path.insert(0, payload["project"])
    from aag.computing_engine.computing_engine import ComputingEngine
    from aag.computing_engine.code_executor import DynamicCodeExecutor
    from aag.expert_search_engine.database.datatype import GraphData, VertexData, EdgeData
    from aag.engine.react_trace import json_value
    graph = GraphData([VertexData(v["vid"], v["properties"]) for v in payload["graph"]["vertices"]],
        [EdgeData(e["src"], e["dst"], e.get("rank"), e["properties"]) for e in payload["graph"]["edges"]])
    engine = ComputingEngine.__new__(ComputingEngine)
    engine.code_executor = DynamicCodeExecutor(timeout=timeout, auto_install=False)
    reconstruction = None
    result = None
    data = payload["data"]
    postprocessing = payload.get("verification_kind") == "postprocessing"
    serialized_graph = isinstance(data, dict) and (data.get("type") == "graph" or ("graph_type" in data and ("nodes" in data or "edges" in data)))
    if postprocessing and serialized_graph:
        probe = "import networkx as nx\ndef process(data):\n    ok = isinstance(data, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))\n    return {'is_graph': ok, 'graph_type': type(data).__name__, 'nodes': data.number_of_nodes() if ok else None, 'edges': data.number_of_edges() if ok else None}\n"
        probed = engine.execute_code(code=probe, data=copy.deepcopy(data), global_graph=graph,
            is_numeric_analysis=False, fallback_to_direct_exec=False, execution_context=payload["execution_context"])
        reconstruction = probed.get("result") if probed.get("success") else None
        nodes, edges = data.get("nodes"), data.get("edges")
        valid = (data.get("graph_type") in {"Graph", "DiGraph", "MultiGraph", "MultiDiGraph"}
            and isinstance(nodes, list) and isinstance(edges, list) and isinstance(reconstruction, dict)
            and reconstruction.get("is_graph") is True and reconstruction.get("graph_type") == data["graph_type"]
            and reconstruction.get("nodes") == len(nodes) and reconstruction.get("edges") == len(edges)
            and data.get("num_nodes", len(nodes)) == len(nodes) and data.get("num_edges", len(edges)) == len(edges))
        if not valid:
            result = {"success": False, "verifier_unsupported": True,
                "error": "Native serialized graph reconstruction could not be established", "input_reconstruction": reconstruction}
    if result is None:
        result = engine.execute_code(code=payload["code"], data=copy.deepcopy(data), global_graph=graph,
            is_numeric_analysis=payload["numeric"], fallback_to_direct_exec=False,
            execution_context=payload["execution_context"])
        if reconstruction is not None:
            result["input_reconstruction"] = reconstruction
        if postprocessing and result.get("success") and isinstance(result.get("result"), dict):
            derived = {key: value for key, value in result["result"].items() if key != "original_result"}
            try:
                json.dumps(derived, allow_nan=False)
            except (TypeError, ValueError) as exc:
                result.update(success=False, error="Native post-processing JSON contract failed: " + type(exc).__name__ + ": " + str(exc),
                              result=None, native_postprocessing_json_checked=True)
            else:
                result["native_postprocessing_json_checked"] = True
    result = json_value(result)
    result.update(gpu_used=False, model_called=False, dependency_installation=False,
        actual_execution_method="ComputingEngine.execute_code",
        computing_engine_sha256=sha(payload["project"] + "/aag/computing_engine/computing_engine.py"))
    Path(output_path).write_bytes(encoded(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, help="Summarize a coverage.jsonl without loading models")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.worker_output)
    elif args.coverage:
        rows = [json.loads(line) for line in args.coverage.read_text().splitlines()]
        print(json.dumps({"rows": len(rows), "supported": sum(r["supported"] for r in rows),
            "passed": sum(r["passed"] for r in rows),
            "unsupported_reasons": dict(Counter(r["reason"] for r in rows if not r["supported"]))}, ensure_ascii=False, indent=2))
