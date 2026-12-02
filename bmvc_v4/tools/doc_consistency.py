"""Document Consistency checker for forensic ID-document agents.

Deterministic, stdlib-only validators for:
  * MRZ (ICAO 9303, TD1/TD2/TD3) — per-field + composite check digits
  * Aadhaar — Verhoeff checksum (table-based)
  * PAN — regex + 4th-char entity-type rule
  * Driver License — US (state-specific), UK, India, Germany, France, permissive

Each method returns: {"pass": bool, "rule_id": str, "details": dict}
"""

from __future__ import annotations
import re
from typing import Optional, Dict, Any, List

# ---------------------------------------------------------------------------
# MRZ check-digit algorithm (ICAO Doc 9303): weights 7,3,1 over digits / A-Z
# ---------------------------------------------------------------------------
_MRZ_WEIGHTS = (7, 3, 1)


def _mrz_char_val(c: str) -> int:
    if c == "<":
        return 0
    if c.isdigit():
        return int(c)
    if "A" <= c <= "Z":
        return ord(c) - 55  # A=10..Z=35
    # Unknown character — treat as 0 but flag via caller
    return 0


def mrz_check_digit(field: str) -> int:
    s = 0
    for i, ch in enumerate(field):
        s += _mrz_char_val(ch) * _MRZ_WEIGHTS[i % 3]
    return s % 10


# ---------------------------------------------------------------------------
# Verhoeff (Aadhaar)
# ---------------------------------------------------------------------------
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_validate(num: str) -> bool:
    """Standard Verhoeff: c=0 after consuming reversed digits including check."""
    if not num.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


# ---------------------------------------------------------------------------
# PAN
# ---------------------------------------------------------------------------
_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
_PAN_ENTITY = set(
    "PCHFATBLJGK")  # valid 4th-char entity codes per Income Tax dept

# ---------------------------------------------------------------------------
# Driver License formats
# ---------------------------------------------------------------------------
# Per-state US patterns (subset — most common); fallback is permissive alnum.
_US_DL_PATTERNS = {
    "CA": r"^[A-Z][0-9]{7}$",
    "NY": r"^([A-Z][0-9]{18}|[0-9]{9}|[0-9]{16}|[A-Z][0-9]{7})$",
    "TX": r"^[0-9]{7,8}$",
    "FL": r"^[A-Z][0-9]{12}$",
    "IL": r"^[A-Z][0-9]{11,12}$",
    "WA": r"^[A-Z0-9*]{12}$",
    "OH": r"^[A-Z][0-9]{4,8}$",
    "PA": r"^[0-9]{8}$",
    "MI": r"^[A-Z][0-9]{12}$",
    "GA": r"^[0-9]{7,9}$",
}
_UK_DL_RE = re.compile(r"^[A-Z9]{5}[0-9]{6}[A-Z9]{2}[A-Z0-9]{3}$")
# India: SS-RR-YYYY-NNNNNNN  (state + RTO + year + serial), dashes optional
_IN_DL_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[0-9]{4}[0-9]{7}$")
_DE_DL_RE = re.compile(r"^[A-Z0-9]{9,11}$")  # German Führerschein number
_FR_DL_RE = re.compile(r"^[0-9]{12}$")  # French permis (new format)
_PERMISSIVE_DL_RE = re.compile(r"^[A-Z0-9\-]{5,20}$")


class DocumentConsistency:
    """Deterministic validators returning structured evidence."""

    # ---------- MRZ ----------
    def check_mrz(self, td_line: str, td_type: int) -> Dict[str, Any]:
        """Validate a full MRZ block.

        td_line: the full MRZ joined with '\\n' (or list joined). We split on
                 whitespace/newline. Lengths: TD1=30x3, TD2=36x2, TD3=44x2.
        td_type: 1, 2, or 3.
        """
        lines = [
            l.strip() for l in re.split(r"[\r\n]+", td_line.strip())
            if l.strip()
        ]
        rule_id = f"MRZ.TD{td_type}"
        details: Dict[str, Any] = {"lines": len(lines), "checks": []}

        expected = {1: (3, 30), 2: (2, 36), 3: (2, 44)}
        if td_type not in expected:
            return {
                "pass": False,
                "rule_id": rule_id,
                "details": {
                    "error": "unknown td_type"
                }
            }
        n_lines, line_len = expected[td_type]
        if len(lines) != n_lines or any(len(l) != line_len for l in lines):
            details["error"] = f"expected {n_lines}x{line_len}, got " \
                               f"{len(lines)}x{[len(l) for l in lines]}"
            return {"pass": False, "rule_id": rule_id, "details": details}

        checks: List[Dict[str, Any]] = []

        def verify(name: str, field: str, cd_char: str) -> bool:
            if not cd_char.isdigit():
                ok = False
                computed = None
            else:
                computed = mrz_check_digit(field)
                ok = (computed == int(cd_char))
            checks.append({
                "field": name,
                "value": field,
                "cd": cd_char,
                "computed": computed,
                "ok": ok
            })
            return ok

        all_ok = True
        if td_type == 1:
            l1, l2, l3 = lines
            # L1: cols 0-4 doc-type/issuer; 5-13 doc#, 14 cd; 15-29 optional
            doc_num = l1[5:14]
            cd_doc = l1[14]
            all_ok &= verify("doc_number", doc_num, cd_doc)
            # L2: 0-5 DOB, 6 cd; 7 sex; 8-13 expiry, 14 cd; 15-17 nat; 18-28 optional; 29 composite
            dob = l2[0:6]
            cd_dob = l2[6]
            exp = l2[8:14]
            cd_exp = l2[14]
            all_ok &= verify("dob", dob, cd_dob)
            all_ok &= verify("expiry", exp, cd_exp)
            composite_src = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
            cd_comp = l2[29]
            all_ok &= verify("composite", composite_src, cd_comp)
        elif td_type == 2:
            l1, l2 = lines
            doc_num = l2[0:9]
            cd_doc = l2[9]
            nat = l2[10:13]
            dob = l2[13:19]
            cd_dob = l2[19]
            sex = l2[20]
            exp = l2[21:27]
            cd_exp = l2[27]
            opt = l2[28:35]
            cd_comp = l2[35]
            all_ok &= verify("doc_number", doc_num, cd_doc)
            all_ok &= verify("dob", dob, cd_dob)
            all_ok &= verify("expiry", exp, cd_exp)
            composite_src = l2[0:10] + l2[13:20] + l2[21:28] + opt
            all_ok &= verify("composite", composite_src, cd_comp)
        else:  # TD3 passport
            l1, l2 = lines
            doc_num = l2[0:9]
            cd_doc = l2[9]
            nat = l2[10:13]
            dob = l2[13:19]
            cd_dob = l2[19]
            sex = l2[20]
            exp = l2[21:27]
            cd_exp = l2[27]
            personal = l2[28:42]
            cd_personal = l2[42]
            cd_comp = l2[43]
            all_ok &= verify("doc_number", doc_num, cd_doc)
            all_ok &= verify("dob", dob, cd_dob)
            all_ok &= verify("expiry", exp, cd_exp)
            all_ok &= verify("personal_number", personal, cd_personal)
            composite_src = l2[0:10] + l2[13:20] + l2[21:28] + l2[28:43]
            all_ok &= verify("composite", composite_src, cd_comp)

        details["checks"] = checks
        return {"pass": bool(all_ok), "rule_id": rule_id, "details": details}

    # ---------- Aadhaar ----------
    def check_aadhaar(self, num: str) -> Dict[str, Any]:
        rule_id = "AADHAAR.VERHOEFF"
        s = re.sub(r"\s+", "", num or "")
        if len(s) != 12 or not s.isdigit():
            return {
                "pass": False,
                "rule_id": rule_id,
                "details": {
                    "error": "must be 12 digits"
                }
            }
        if s[0] in "01":
            # UIDAI: first digit cannot be 0 or 1
            return {
                "pass": False,
                "rule_id": rule_id,
                "details": {
                    "error": "first digit must be 2-9"
                }
            }
        ok = verhoeff_validate(s)
        return {
            "pass": ok,
            "rule_id": rule_id,
            "details": {
                "value": s,
                "verhoeff": ok
            }
        }

    # ---------- PAN ----------
    def check_pan(self, num: str) -> Dict[str, Any]:
        rule_id = "PAN.REGEX+ENTITY"
        s = (num or "").strip().upper()
        if not _PAN_RE.match(s):
            return {
                "pass": False,
                "rule_id": rule_id,
                "details": {
                    "error": "regex_fail",
                    "value": s
                }
            }
        entity = s[3]
        if entity not in _PAN_ENTITY:
            return {
                "pass": False,
                "rule_id": rule_id,
                "details": {
                    "error": "bad_entity_code",
                    "char": entity
                }
            }
        return {
            "pass": True,
            "rule_id": rule_id,
            "details": {
                "value": s,
                "entity": entity
            }
        }

    # ---------- Driver License ----------
    def check_dl(self,
                 num: str,
                 state_hint: Optional[str] = None) -> Dict[str, Any]:
        rule_id = "DL.FORMAT"
        s = (num or "").strip().upper().replace(" ", "")
        if not s:
            return {
                "pass": False,
                "rule_id": rule_id,
                "details": {
                    "error": "empty"
                }
            }
        hint = (state_hint or "").upper()

        # US state-specific
        if hint in _US_DL_PATTERNS:
            ok = bool(re.match(_US_DL_PATTERNS[hint], s))
            return {
                "pass": ok,
                "rule_id": f"DL.US.{hint}",
                "details": {
                    "value": s,
                    "state": hint
                }
            }
        # Country hints
        if hint in ("UK", "GB"):
            ok = bool(_UK_DL_RE.match(s))
            return {"pass": ok, "rule_id": "DL.UK", "details": {"value": s}}
        if hint == "IN":
            ok = bool(_IN_DL_RE.match(s.replace("-", "")))
            return {"pass": ok, "rule_id": "DL.IN", "details": {"value": s}}
        if hint == "DE":
            ok = bool(_DE_DL_RE.match(s))
            return {"pass": ok, "rule_id": "DL.DE", "details": {"value": s}}
        if hint == "FR":
            ok = bool(_FR_DL_RE.match(s))
            return {"pass": ok, "rule_id": "DL.FR", "details": {"value": s}}

        # No hint: try every pattern; pass if any matches
        candidates = []
        for st, pat in _US_DL_PATTERNS.items():
            if re.match(pat, s):
                candidates.append(f"US.{st}")
        for name, rx in (("UK", _UK_DL_RE), ("IN", _IN_DL_RE),
                         ("DE", _DE_DL_RE), ("FR", _FR_DL_RE)):
            if rx.match(s.replace("-", "") if name == "IN" else s):
                candidates.append(name)
        if candidates:
            return {
                "pass": True,
                "rule_id": "DL.MATCH_ANY",
                "details": {
                    "value": s,
                    "matches": candidates
                }
            }
        # Permissive fallback (still rejects clearly invalid)
        ok = bool(_PERMISSIVE_DL_RE.match(s))
        return {
            "pass": ok,
            "rule_id": "DL.PERMISSIVE",
            "details": {
                "value": s,
                "warning": "no_specific_match"
            }
        }

    # ---------- Router ----------
    def auto_check(self,
                   field_name: str,
                   value: str,
                   doc_hint: Optional[dict] = None) -> Dict[str, Any]:
        f = (field_name or "").lower()
        doc_hint = doc_hint or {}
        if "mrz" in f:
            td = int(doc_hint.get("td_type", 3))
            return self.check_mrz(value, td)
        if "aadhaar" in f or "uid" in f:
            return self.check_aadhaar(value)
        if "pan" in f:
            return self.check_pan(value)
        if "dl" in f or "license" in f or "licence" in f:
            return self.check_dl(value, doc_hint.get("state"))
        return {
            "pass": False,
            "rule_id": "AUTO.NO_ROUTE",
            "details": {
                "field": field_name
            }
        }


# ===========================================================================
# NOVEL: CrossFieldChecksumInference
# ---------------------------------------------------------------------------
# Beyond passive checksum verification — recompute the expected check digits
# from OCR-extracted data fields and diff vs. the visible printed check
# digits. When a check fails, *implicate* which data field was likely
# tampered (the one feeding the failed check). For MRZ TD3, this includes
# the composite check digit which is computed over multiple sub-fields, so
# a failed composite check with passing per-field checks implicates a
# specific sub-field that was edited consistently with its own check digit
# but not the composite.
# ===========================================================================


def verhoeff_compute_check(prefix: str) -> Optional[str]:
    """Compute the Verhoeff check digit for a numeric prefix (without check).

    Returns the single-digit check character, or None if the input is invalid.
    Algorithm: standard Verhoeff dihedral group D5, multiplication + perm.
    """
    if not prefix.isdigit() or len(prefix) == 0:
        return None
    # The check digit `c_check` satisfies: D(c_check, P(0, c_check)) folds to 0
    # for the full reversed-with-check sequence. Equivalently, we compute the
    # state from the data alone and look up which appended digit zeros it.
    c = 0
    # Append a placeholder 0 at position 0, then iterate data digits at i+1.
    for i, ch in enumerate(reversed(prefix)):
        # data digit lives at position (i+1) when we treat the eventual check
        # as the zeroth (rightmost) element.
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    # Inverse mapping in D5: find x such that _VERHOEFF_D[c][x] = 0
    inv_for_c = [None] * 10
    for x in range(10):
        if _VERHOEFF_D[c][x] == 0:
            return str(x)
    return None


def infer_mrz_field_checks(td_line: str, td_type: int = 3) -> Dict[str, Any]:
    """Recompute every check digit inside an MRZ line and diff vs. visible.

    Returns:
        {
          "td_type": int,
          "per_check": [
            {"name": "doc_number"|"dob"|"exp"|"personal"|"composite",
             "expected": str, "observed": str, "match": bool},
            ...
          ],
          "implicated_fields": list[str],  # fields whose check failed
          "n_failures": int,
        }
    """
    line = (td_line or "").replace(" ", "").upper()
    out: Dict[str, Any] = {
        "td_type": td_type,
        "per_check": [],
        "implicated_fields": [],
        "n_failures": 0,
    }
    try:
        if td_type == 3 and len(line) >= 88:
            # Standard TD3: two lines of 44 chars each, joined here
            l1 = line[:44]
            l2 = line[44:88]
            data = {
                "doc_number": (l2[0:9], l2[9]),  # cols 1-9, check col 10
                "dob": (l2[13:19], l2[19]),  # cols 14-19, check col 20
                "exp": (l2[21:27], l2[27]),  # cols 22-27, check col 28
                "personal": (l2[28:42], l2[42]),  # cols 29-42, check col 43
            }
            for name, (field, observed) in data.items():
                expected = str(mrz_check_digit(field))
                ok = (expected == observed)
                out["per_check"].append({
                    "name": name,
                    "expected": expected,
                    "observed": observed,
                    "match": ok,
                })
                if not ok:
                    out["implicated_fields"].append(name)
                    out["n_failures"] += 1
            # Composite check covers cols 1-10, 14-20, 22-43 of line 2 + final
            composite_input = (l2[0:10] + l2[13:20] + l2[21:43])
            expected_comp = str(mrz_check_digit(composite_input))
            observed_comp = l2[43]
            ok = (expected_comp == observed_comp)
            out["per_check"].append({
                "name": "composite",
                "expected": expected_comp,
                "observed": observed_comp,
                "match": ok,
            })
            if not ok:
                # composite implicates ANY sub-field that was changed
                # consistently with its own digit but inconsistently overall;
                # add a marker rather than a specific field.
                out["implicated_fields"].append("composite_only")
                out["n_failures"] += 1
        elif td_type == 1 and len(line) >= 90:
            # TD1: 3 lines of 30 chars each
            l1 = line[:30]
            l2 = line[30:60]
            l3 = line[60:90]
            data = {
                "doc_number": (l1[5:14], l1[14]),
                "dob": (l2[0:6], l2[6]),
                "exp": (l2[8:14], l2[14]),
            }
            for name, (field, observed) in data.items():
                expected = str(mrz_check_digit(field))
                ok = (expected == observed)
                out["per_check"].append({
                    "name": name,
                    "expected": expected,
                    "observed": observed,
                    "match": ok,
                })
                if not ok:
                    out["implicated_fields"].append(name)
                    out["n_failures"] += 1
            # Composite for TD1
            composite_input = (l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29])
            expected_comp = str(mrz_check_digit(composite_input))
            observed_comp = l2[29]
            ok = (expected_comp == observed_comp)
            out["per_check"].append({
                "name": "composite",
                "expected": expected_comp,
                "observed": observed_comp,
                "match": ok,
            })
            if not ok:
                out["implicated_fields"].append("composite_only")
                out["n_failures"] += 1
        elif td_type == 2 and len(line) >= 72:
            l1 = line[:36]
            l2 = line[36:72]
            data = {
                "doc_number": (l2[0:9], l2[9]),
                "dob": (l2[13:19], l2[19]),
                "exp": (l2[21:27], l2[27]),
            }
            for name, (field, observed) in data.items():
                expected = str(mrz_check_digit(field))
                ok = (expected == observed)
                out["per_check"].append({
                    "name": name,
                    "expected": expected,
                    "observed": observed,
                    "match": ok,
                })
                if not ok:
                    out["implicated_fields"].append(name)
                    out["n_failures"] += 1
            composite_input = (l2[0:10] + l2[13:20] + l2[21:35])
            expected_comp = str(mrz_check_digit(composite_input))
            observed_comp = l2[35]
            ok = (expected_comp == observed_comp)
            out["per_check"].append({
                "name": "composite",
                "expected": expected_comp,
                "observed": observed_comp,
                "match": ok,
            })
            if not ok:
                out["implicated_fields"].append("composite_only")
                out["n_failures"] += 1
        else:
            out["error"] = f"unsupported_td_type_or_line_length: td={td_type} len={len(line)}"
    except Exception as e:
        out["error"] = str(e)
    return out


def infer_aadhaar_check(num: str) -> Dict[str, Any]:
    """Recompute Verhoeff check digit from first 11 digits of Aadhaar."""
    s = (num or "").replace(" ", "").replace("-", "")
    if not (s.isdigit() and len(s) == 12):
        return {
            "valid_format": False,
            "expected": None,
            "observed": None,
            "match": None
        }
    expected = verhoeff_compute_check(s[:11])
    observed = s[11]
    return {
        "valid_format": True,
        "expected": expected,
        "observed": observed,
        "match": expected == observed,
        "implicated_field": "aadhaar" if expected != observed else None,
    }


def cross_field_checksum_inference(fields: Dict[str, str]) -> Dict[str, Any]:
    """Run check-digit re-derivation across all checksummed fields in a doc.

    Input:
        fields: {"mrz_line": "...", "td_type": 3, "aadhaar": "...", "pan": "..."}
                (any subset; missing fields are skipped)

    Output:
        {
          "summary": {"n_checks": N, "n_failures": F, "any_implicated": bool},
          "mrz":     {<infer_mrz_field_checks output>}    if mrz_line present,
          "aadhaar": {<infer_aadhaar_check output>}        if aadhaar present,
          "pan":     {<basic format diff>}                 if pan present,
          "implicated_fields": [list of field names whose check failed],
        }
    """
    summary = {"n_checks": 0, "n_failures": 0, "any_implicated": False}
    result: Dict[str, Any] = {"summary": summary, "implicated_fields": []}
    # MRZ
    if "mrz_line" in fields:
        mrz_out = infer_mrz_field_checks(fields["mrz_line"],
                                         td_type=int(fields.get("td_type", 3)))
        result["mrz"] = mrz_out
        summary["n_checks"] += len(mrz_out.get("per_check", []))
        summary["n_failures"] += mrz_out.get("n_failures", 0)
        result["implicated_fields"].extend(
            f"mrz.{f}" for f in mrz_out.get("implicated_fields", []))
    # Aadhaar
    if "aadhaar" in fields:
        aa = infer_aadhaar_check(fields["aadhaar"])
        result["aadhaar"] = aa
        summary["n_checks"] += 1 if aa["valid_format"] else 0
        if aa.get("match") is False:
            summary["n_failures"] += 1
            result["implicated_fields"].append("aadhaar")
    # PAN — has no checksum; we re-verify format + entity-code only
    if "pan" in fields:
        from re import match as _m
        s = (fields["pan"] or "").upper().strip()
        ok = bool(_m(r"^[A-Z]{5}[0-9]{4}[A-Z]$", s))
        entity_ok = ok and s[3] in _PAN_ENTITY
        result["pan"] = {"format_ok": ok, "entity_ok": entity_ok}
        summary["n_checks"] += 1
        if not entity_ok:
            summary["n_failures"] += 1
            result["implicated_fields"].append("pan")
    summary["any_implicated"] = len(result["implicated_fields"]) > 0
    return result


if __name__ == "__main__":
    dc = DocumentConsistency()
    print("--- basic validators ---")
    print(dc.check_pan("ABCPA1234E"))
    print(dc.check_aadhaar("234567890124"))
    print("--- cross-field inference (novel) ---")
    # ICAO 9303 Part 4 UTOPIA sample MRZ TD3 (truncated to two-line concat)
    mrz_td3 = ("P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
               "L898902C36UTO7408122F1204159ZE184226B<<<<<10")
    out = cross_field_checksum_inference({
        "mrz_line": mrz_td3,
        "td_type": 3,
        "aadhaar": "234567890124",
        "pan": "ABCPA1234E",
    })
    import json as _json
    print(_json.dumps(out, indent=2))
