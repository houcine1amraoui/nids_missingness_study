"""Feature definitions for the network-flow study.

Leakage columns (ts, IPs, ports, uid) are never model features; ts is kept only
to build chronological splits and burst outages.

Structural absence (Zeek "-": the field does not apply to this flow) is encoded
as a real value: category "-" for categoricals, -1 for numerics. Injected
missingness is always NaN, so the two never mix.
"""
from __future__ import annotations

GROUPS: dict[str, dict[str, list[str]]] = {
    "conn": {
        "num": ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts",
                "src_ip_bytes", "dst_pkts", "dst_ip_bytes"],
        "cat": ["proto", "service", "conn_state"],
    },
    "dns": {"num": ["dns_qclass", "dns_qtype", "dns_rcode"],
            "cat": ["dns_aa", "dns_rd", "dns_ra", "dns_rejected"]},
    "ssl": {"num": [], "cat": ["ssl_version", "ssl_cipher", "ssl_resumed", "ssl_established"]},
    "http": {"num": ["http_trans_depth", "http_request_body_len", "http_response_body_len",
                     "http_status_code"],
             "cat": ["http_method", "http_version", "http_orig_mime_types", "http_resp_mime_types"]},
    "weird": {"num": [], "cat": ["weird_name", "weird_notice"]},
}

# Free-text / near-identifier fields: excluded by default (--include-text adds them as categoricals)
TEXT_COLS = {"dns": ["dns_query"], "ssl": ["ssl_subject", "ssl_issuer"],
             "http": ["http_uri", "http_user_agent"], "weird": ["weird_addl"]}

LEAKAGE_COLS = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "uid", "http_referrer"]
TARGET = "type"
LABEL = "label"
STRUCTURAL_NUM = -1.0
STRUCTURAL_CAT = "-"

# Top conn features from the network audit (feature-importance order)
KEY_FEATURES = ["src_ip_bytes", "conn_state", "duration", "src_bytes", "dst_pkts",
                "dst_ip_bytes", "dst_bytes", "src_pkts", "proto"]


def feature_lists(include_text: bool = False) -> tuple[list[str], list[str], dict[str, str]]:
    num, cat, group_of = [], [], {}
    for g, d in GROUPS.items():
        extra = TEXT_COLS.get(g, []) if include_text else []
        for c in d["num"]:
            num.append(c); group_of[c] = g
        for c in d["cat"] + extra:
            cat.append(c); group_of[c] = g
    return num, cat, group_of
