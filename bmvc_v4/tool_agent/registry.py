"""ForensicCoT v4 tool registry.

Each tool is described by a JSON schema usable both for (a) Qwen3-VL function
calling and (b) runtime validation of arguments / results. Actual tool
implementations live in ``bmvc_v4/tools/`` — here we only keep async stubs
that dispatch to them. The stubs allow the controller to be developed and
unit-tested before the heavy backbones (ArcFace, DINOv3, CLIP) are wired up.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

try:
    import jsonschema
except ImportError:  # validation becomes a no-op if jsonschema missing
    jsonschema = None

log = logging.getLogger("forensiccot.registry")


# ---------------------------------------------------------------------------
# Tool dataclass
# ---------------------------------------------------------------------------
@dataclass
class Tool:
    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    latency_budget_ms: int
    cost: float
    impl: Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


# ---------------------------------------------------------------------------
# JSON schemas
# ---------------------------------------------------------------------------
_BBOX = {
    "type": "array",
    "items": {
        "type": "number"
    },
    "minItems": 4,
    "maxItems": 4,
    "description": "Pixel bbox [x1,y1,x2,y2] in image coordinates.",
}

OCR_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string",
            "description": "Image handle (e.g. $IMG)."
        },
        "region": {
            **_BBOX, "description": "Optional crop region."
        },
    },
    "required": ["image"],
}
OCR_OUT = {
    "type": "object",
    "properties": {
        "tokens": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string"
                    },
                    "bbox": _BBOX,
                    "conf": {
                        "type": "number"
                    },
                },
                "required": ["text", "bbox", "conf"],
            },
        }
    },
    "required": ["tokens"],
}

FACE_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string"
        }
    },
    "required": ["image"],
}
FACE_OUT = {
    "type": "object",
    "properties": {
        "faces": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox": _BBOX,
                    "conf": {
                        "type": "number"
                    }
                },
                "required": ["bbox", "conf"],
            },
        }
    },
    "required": ["faces"],
}

ARC_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string"
        },
        "face1_bbox": _BBOX,
        "face2_bbox": _BBOX,
    },
    "required": ["image", "face1_bbox", "face2_bbox"],
}
ARC_OUT = {
    "type": "object",
    "properties": {
        "cos_sim": {
            "type": "number"
        }
    },
    "required": ["cos_sim"],
}

TEMPORAL_IN = {
    "type": "object",
    "properties": {
        "dates": {
            "type": "object",
            "properties": {
                "dob": {
                    "type": "string"
                },
                "doi": {
                    "type": "string"
                },
                "doe": {
                    "type": "string"
                },
            },
        }
    },
    "required": ["dates"],
}
TEMPORAL_OUT = {
    "type": "object",
    "properties": {
        "violations": {
            "type": "array",
            "items": {
                "type": "string"
            }
        }
    },
    "required": ["violations"],
}

BILINGUAL_IN = {
    "type": "object",
    "properties": {
        "native_text": {
            "type": "string"
        },
        "latin_text": {
            "type": "string"
        },
        "lang": {
            "type": "string"
        },
    },
    "required": ["native_text", "latin_text", "lang"],
}
BILINGUAL_OUT = {
    "type": "object",
    "properties": {
        "match": {
            "type": "boolean"
        },
        "edit_dist": {
            "type": "integer"
        },
    },
    "required": ["match", "edit_dist"],
}

TRUNC_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string"
        },
        "year_token_bbox": _BBOX,
    },
    "required": ["image", "year_token_bbox"],
}
TRUNC_OUT = {
    "type": "object",
    "properties": {
        "truncated": {
            "type": "boolean"
        }
    },
    "required": ["truncated"],
}

DOC_IN = {
    "type": "object",
    "properties": {
        "field_name": {
            "type": "string"
        },
        "value": {
            "type": "string"
        },
        "doc_type": {
            "type": "string",
            "enum": ["mrz", "aadhaar", "pan", "voter", "passport", "generic"]
        },
    },
    "required": ["field_name", "value", "doc_type"],
}
DOC_OUT = {
    "type": "object",
    "properties": {
        "pass": {
            "type": "boolean"
        },
        "rule_id": {
            "type": "string"
        },
    },
    "required": ["pass", "rule_id"],
}

DINO_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string"
        },
        "regions": {
            "type": "array",
            "items": _BBOX
        },
    },
    "required": ["image"],
}
DINO_OUT = {
    "type": "object",
    "properties": {
        "ranked": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox": _BBOX,
                    "score": {
                        "type": "number"
                    }
                },
                "required": ["bbox", "score"],
            },
        }
    },
    "required": ["ranked"],
}

CLIP_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string"
        },
        "face_bbox": _BBOX,
        "attr_text": {
            "type": "string"
        },
    },
    "required": ["image", "face_bbox", "attr_text"],
}
CLIP_OUT = {
    "type": "object",
    "properties": {
        "cos_sim": {
            "type": "number"
        }
    },
    "required": ["cos_sim"],
}

# --------- novel tools (v4 additions) -----------------------------------
_BBOX_NORM = {
    "type": "array",
    "items": {
        "type": "number"
    },
    "minItems": 4,
    "maxItems": 4,
    "description": "Normalised bbox [x0,y0,x1,y1] with coords in [0,1].",
}

XCHK_IN = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "object",
            "properties": {
                "mrz_line": {
                    "type": "string"
                },
                "td_type": {
                    "type": "integer",
                    "enum": [1, 2, 3]
                },
                "aadhaar": {
                    "type": "string"
                },
                "pan": {
                    "type": "string"
                },
            },
            "additionalProperties": True,
            "description":
            "Subset of checksummed fields read from the document.",
        }
    },
    "required": ["fields"],
}
XCHK_OUT = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "object",
            "properties": {
                "n_checks": {
                    "type": "integer"
                },
                "n_failures": {
                    "type": "integer"
                },
                "any_implicated": {
                    "type": "boolean"
                },
            },
            "required": ["n_checks", "n_failures", "any_implicated"],
        },
        "implicated_fields": {
            "type": "array",
            "items": {
                "type": "string"
            },
        },
    },
    "required": ["summary", "implicated_fields"],
}

GUIL_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string",
            "description": "Path to the image on disk."
        },
        "regions": {
            "type": "array",
            "items": _BBOX_NORM,
            "description": "Candidate regions in normalised coords to score.",
        },
    },
    "required": ["image", "regions"],
}
GUIL_OUT = {
    "type": "object",
    "properties": {
        "reports": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bbox": _BBOX_NORM,
                    "flow_score": {
                        "type": "number"
                    },
                    "band": {
                        "type": "array",
                        "items": {
                            "type": "number"
                        },
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
                "required": ["bbox", "flow_score", "band"],
            },
        }
    },
    "required": ["reports"],
}

TPL_IN = {
    "type": "object",
    "properties": {
        "image": {
            "type": "string",
            "description": "Path to the image on disk."
        },
        "bbox_norm": _BBOX_NORM,
        "field_type": {
            "type":
            "string",
            "description":
            "Optional field label (e.g. 'name','dob','photo','mrz').",
        },
    },
    "required": ["image", "bbox_norm"],
}
TPL_OUT = {
    "type": "object",
    "properties": {
        "mahalanobis": {
            "type": "number"
        },
        "template": {
            "type": "string"
        },
        "field_type": {
            "type": "string"
        },
        "fallback": {
            "type": "boolean"
        },
        "prior_n": {
            "type": "integer"
        },
    },
    "required":
    ["mahalanobis", "template", "field_type", "fallback", "prior_n"],
}


# ---------------------------------------------------------------------------
# Async stub factory — defers to bmvc_v4/tools/<name>.py if present
# ---------------------------------------------------------------------------
def _stub_for(
        tool_name: str
) -> Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]:

    async def _call(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            mod = importlib.import_module(f"bmvc_v4.tools.{tool_name}")
            fn = getattr(mod, "run", None)
            if fn is None:
                raise AttributeError(f"{tool_name}.run missing")
            if asyncio.iscoroutinefunction(fn):
                return await fn(**args)
            return await asyncio.to_thread(fn, **args)
        except (ImportError, AttributeError) as e:
            log.warning("tool %s not yet implemented: %s", tool_name, e)
            return {"_stub": True, "tool": tool_name, "args": args}

    _call.__name__ = f"{tool_name}_stub"
    return _call


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class ToolRegistry:

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    # ------- registration -------------------------------------------------
    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool

    # ------- introspection -----------------------------------------------
    def names(self) -> List[str]:
        return list(self._tools)

    def openai_schema(self) -> List[Dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def describe_for_prompt(self) -> str:
        lines = []
        for t in self._tools.values():
            lines.append(
                f"- {t.name}: {t.description} (<= {t.latency_budget_ms} ms)")
        return "\n".join(lines)

    # ------- validation --------------------------------------------------
    def _validate(self, schema: Dict[str, Any],
                  payload: Dict[str, Any]) -> Optional[str]:
        if jsonschema is None:
            return None
        try:
            jsonschema.validate(payload, schema)
            return None
        except jsonschema.ValidationError as e:
            return str(e.message)

    def validate_input(self, name: str, args: Dict[str, Any]) -> Optional[str]:
        if name not in self._tools:
            return f"unknown_tool:{name}"
        return self._validate(self._tools[name].input_schema, args)

    # ------- dispatch ----------------------------------------------------
    async def dispatch(self, name: str, args: Dict[str,
                                                   Any]) -> Dict[str, Any]:
        if name not in self._tools:
            return {"error": "unknown_tool", "tool": name}
        tool = self._tools[name]
        err = self._validate(tool.input_schema, args)
        if err is not None:
            return {"error": "schema", "detail": err}
        t0 = time.time()
        try:
            result = await asyncio.wait_for(tool.impl(args),
                                            timeout=tool.latency_budget_ms /
                                            1000.0)
        except asyncio.TimeoutError:
            return {
                "error": "timeout",
                "tool": name,
                "budget_ms": tool.latency_budget_ms
            }
        except Exception as e:  # pragma: no cover
            log.exception("tool %s crashed", name)
            return {"error": "exception", "detail": repr(e)}
        latency_ms = int((time.time() - t0) * 1000)
        err = self._validate(tool.output_schema, result)
        if err is not None:
            log.warning("tool %s returned schema-invalid payload: %s", name,
                        err)
        return {"result": result, "latency_ms": latency_ms}


# ---------------------------------------------------------------------------
# Novel-tool impls (v4) — lazy imports; heavy deps loaded only on first call
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TEMPLATE_PRIOR = _REPO_ROOT / "artifacts" / "template_coherence_prior.json"


def template_prior_path() -> str:
    """Template-coherence prior JSON (fit with bmvc_v4/tools/template_coherence.py).

    Override with the TAMPERLENS_TEMPLATE_PRIOR environment variable.
    """
    return os.environ.get("TAMPERLENS_TEMPLATE_PRIOR",
                          str(_DEFAULT_TEMPLATE_PRIOR))


# Module-level lazy singletons so we don't reload cv2/json/priors per call.
_guilloche_singleton = None
_template_singleton = None


def _get_guilloche():
    global _guilloche_singleton
    if _guilloche_singleton is None:
        from bmvc_v4.tools.guilloche_flow import GuillocheFlowConsistency
        _guilloche_singleton = GuillocheFlowConsistency()
    return _guilloche_singleton


def _get_template_coherence(prior_path: Optional[str] = None):
    global _template_singleton
    if _template_singleton is None:
        prior_path = prior_path or template_prior_path()
        from bmvc_v4.tools.template_coherence import TemplateCoherence
        _template_singleton = TemplateCoherence.load(prior_path)
    return _template_singleton


def _call_cross_field_checksum(
) -> Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]:

    async def _impl(args: Dict[str, Any]) -> Dict[str, Any]:

        def _run() -> Dict[str, Any]:
            # Lazy import — no heavy deps, but keep the pattern consistent.
            from bmvc_v4.tools.doc_consistency import (
                cross_field_checksum_inference, )
            fields = args.get("fields") or {}
            out = cross_field_checksum_inference(fields)
            # Ensure schema-required keys exist.
            out.setdefault("implicated_fields", [])
            out.setdefault("summary", {
                "n_checks": 0,
                "n_failures": 0,
                "any_implicated": False
            })
            return out

        return await asyncio.to_thread(_run)

    _impl.__name__ = "cross_field_checksum_inference_impl"
    return _impl


def _call_guilloche_flow(
) -> Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]:

    async def _impl(args: Dict[str, Any]) -> Dict[str, Any]:

        def _run() -> Dict[str, Any]:
            import cv2  # heavy
            image_path = args["image"]
            regions = args.get("regions") or []
            img = cv2.imread(image_path)
            if img is None:
                return {"reports": [], "error": f"could not load {image_path}"}
            gfc = _get_guilloche()
            reports = gfc.rank(img, regions)
            out_reports = []
            for r in reports:
                out_reports.append({
                    "bbox":
                    list(map(float, r.bbox_norm)),
                    "flow_score":
                    float(r.flow_score),
                    "band": [float(r.band[0]),
                             float(r.band[1])],
                })
            return {"reports": out_reports}

        return await asyncio.to_thread(_run)

    _impl.__name__ = "guilloche_flow_consistency_impl"
    return _impl


def _call_template_coherence(
) -> Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]:

    async def _impl(args: Dict[str, Any]) -> Dict[str, Any]:

        def _run() -> Dict[str, Any]:
            tc = _get_template_coherence()
            image_path = args["image"]
            bbox_norm = args["bbox_norm"]
            field_type = args.get("field_type")
            res = tc.score(image_path, bbox_norm, field_type)
            # Coerce types so schema validation is happy.
            return {
                "mahalanobis": float(res.get("mahalanobis", 0.0)),
                "template": str(res.get("template", "unknown")),
                "field_type": str(res.get("field_type", "ANY")),
                "fallback": bool(res.get("fallback", False)),
                "prior_n": int(res.get("prior_n", 0)),
            }

        return await asyncio.to_thread(_run)

    _impl.__name__ = "template_coherence_impl"
    return _impl


# ---------------------------------------------------------------------------
# Default registry
# ---------------------------------------------------------------------------
def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()

    reg.register(
        Tool(
            name="ocr",
            description=
            "Read text from the image (or a sub-region). Returns tokens with bboxes and confidences.",
            input_schema=OCR_IN,
            output_schema=OCR_OUT,
            latency_budget_ms=4000,
            cost=1.0,
            impl=_stub_for("ocr"),
        ))
    reg.register(
        Tool(
            name="face_detect",
            description=
            "Detect all faces in the image and return their bboxes.",
            input_schema=FACE_IN,
            output_schema=FACE_OUT,
            latency_budget_ms=2000,
            cost=1.0,
            impl=_stub_for("face_detect"),
        ))
    reg.register(
        Tool(
            name="arcface_compare",
            description=
            "Cosine similarity between two face crops using ArcFace embeddings.",
            input_schema=ARC_IN,
            output_schema=ARC_OUT,
            latency_budget_ms=3000,
            cost=2.0,
            impl=_stub_for("arcface_compare"),
        ))
    reg.register(
        Tool(
            name="temporal_check",
            description="Check that DOB < DOI < DOE and ages are plausible.",
            input_schema=TEMPORAL_IN,
            output_schema=TEMPORAL_OUT,
            latency_budget_ms=100,
            cost=0.1,
            impl=_stub_for("temporal_check"),
        ))
    reg.register(
        Tool(
            name="bilingual_check",
            description=
            "Compare native-script and Latin transliteration for the same field.",
            input_schema=BILINGUAL_IN,
            output_schema=BILINGUAL_OUT,
            latency_budget_ms=500,
            cost=0.3,
            impl=_stub_for("bilingual_check"),
        ))
    reg.register(
        Tool(
            name="truncation_check",
            description=
            "Detect copy-paste truncation artifacts around a year token.",
            input_schema=TRUNC_IN,
            output_schema=TRUNC_OUT,
            latency_budget_ms=1500,
            cost=1.0,
            impl=_stub_for("truncation_check"),
        ))
    reg.register(
        Tool(
            name="doc_consistency",
            description=
            "Run document-specific validators (MRZ checksum, Aadhaar Verhoeff, PAN regex, etc).",
            input_schema=DOC_IN,
            output_schema=DOC_OUT,
            latency_budget_ms=200,
            cost=0.1,
            impl=_stub_for("doc_consistency"),
        ))
    reg.register(
        Tool(
            name="dinov3_suspicion_rank",
            description="Rank candidate regions by DINOv3 patch anomaly score.",
            input_schema=DINO_IN,
            output_schema=DINO_OUT,
            latency_budget_ms=5000,
            cost=3.0,
            impl=_stub_for("dinov3_suspicion_rank"),
        ))
    reg.register(
        Tool(
            name="clip_face_attribute",
            description=
            "CLIP similarity between a face crop and a free-form attribute prompt (e.g. 'asian male, 30s').",
            input_schema=CLIP_IN,
            output_schema=CLIP_OUT,
            latency_budget_ms=2500,
            cost=1.5,
            impl=_stub_for("clip_face_attribute"),
        ))

    # ---------------- novel v4 tools (10–12) -----------------------------
    reg.register(
        Tool(
            name="cross_field_checksum_inference",
            description=
            "Re-derive expected check digits across MRZ / Aadhaar / PAN and "
            "report which fields are implicated by checksum failures.",
            input_schema=XCHK_IN,
            output_schema=XCHK_OUT,
            latency_budget_ms=300,
            cost=0.1,
            impl=_call_cross_field_checksum(),
        ))
    reg.register(
        Tool(
            name="guilloche_flow_consistency",
            description=
            "Score guilloché pattern continuity under candidate regions via "
            "radial FFT band energy; low flow_score = paste-over suspect.",
            input_schema=GUIL_IN,
            output_schema=GUIL_OUT,
            latency_budget_ms=6000,
            cost=2.0,
            impl=_call_guilloche_flow(),
        ))
    reg.register(
        Tool(
            name="template_coherence",
            description=
            "Mahalanobis distance of a region's geometry against a per-template "
            "per-field Gaussian prior; large = field placement is off-template.",
            input_schema=TPL_IN,
            output_schema=TPL_OUT,
            latency_budget_ms=300,
            cost=0.1,
            impl=_call_template_coherence(),
        ))

    return reg


if __name__ == "__main__":  # quick smoke
    r = build_default_registry()
    print(json.dumps(r.openai_schema(), indent=2))
