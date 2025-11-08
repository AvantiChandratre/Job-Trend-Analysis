#!/usr/bin/env python3

"""
MVP Step 2b: LLM checking, zero-arg script.

Flow:
- Auto-load .env
- Find job-responsibilities with responsibilityId null and similarityScore >= 0.65
- Build a candidate panel (prefer stored candidates; else compute quick top-5 by cosine)
- Call LLM (gpt-4o-mini) with responsibility text/tools and candidate panel
- If exact_match: increment canonical frequency/toolsWithFreq and link the job-responsibility
- If no_match: create a new canonical (frequency=1, toolsWithFreq from R, embedding from R) and link
- Print concise logs per item
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
    from bson import ObjectId
    import certifi
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install: pip install pymongo certifi python-dotenv openai")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# ---------------------- Config and Connections ---------------------- #

def load_env() -> Dict[str, Any]:
    if load_dotenv:
        env_file = Path(__file__).parent / ".env"
        if env_file.exists():
            load_dotenv(env_file)
        else:
            load_dotenv()

    cfg = {
        "MONGO_URI": os.getenv("MONGO_URI") or os.getenv("MONGODB_URI"),
        "DB_NAME": os.getenv("DB_NAME", "mentor_me_db"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "LLM_MODEL": os.getenv("LLM_MODEL", "gpt-4o-mini"),
        "MATCH_THRESHOLD": float(os.getenv("MATCH_THRESHOLD", "0.65")),
        "CANDIDATE_PANEL_SIZE": 5,
    }
    if not cfg["MONGO_URI"]:
        print("Error: MONGO_URI/MONGODB_URI is required", file=sys.stderr)
        sys.exit(1)
    if not cfg["OPENAI_API_KEY"]:
        print("Error: OPENAI_API_KEY is required", file=sys.stderr)
        sys.exit(1)
    if OpenAI is None:
        print("Error: openai package not installed. pip install openai", file=sys.stderr)
        sys.exit(1)
    return cfg


def mongo_client(uri: str) -> MongoClient:
    try:
        client = MongoClient(uri, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=15000)
        client.admin.command("ping")
        print("Connected to MongoDB")
        return client
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        print(f"MongoDB connection error: {type(e).__name__}: {e}")
        sys.exit(5)


# ---------------------- Helpers ---------------------- #

def fetch_job_resp(db, jr_id: ObjectId) -> Optional[Dict[str, Any]]:
    return db["job-responsibilities"].find_one({"_id": jr_id})


def resolve_tools(db, raw_tools: List[str]) -> List[ObjectId]:
    if not raw_tools:
        return []
    tool_ids: List[ObjectId] = []
    seen = set()
    for name in raw_tools:
        q = {
            "$or": [
                {"tool": {"$regex": f"^{name}$", "$options": "i"}},
                {"name": {"$regex": f"^{name}$", "$options": "i"}},
            ]
        }
        doc = db["tools"].find_one(q, {"_id": 1})
        if doc and doc["_id"] not in seen:
            seen.add(doc["_id"])
            tool_ids.append(doc["_id"])
        else:
            print(f"  warn: tool not found → {name}")
    return tool_ids


def select_candidates(cfg: Dict[str, Any], db, r_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Prefer stored candidates; else compute quick top-5 by cosine."""
    size = cfg["CANDIDATE_PANEL_SIZE"]
    stored = r_doc.get("matchedResponsibilityCandidates") or []
    norm: List[Dict[str, Any]] = []
    for c in stored:
        try:
            _id = c.get("_id") or c.get("id")
            if isinstance(_id, str):
                _id = ObjectId(_id)
            sim = float(c.get("similarity", 0.0))
            text = c.get("text") or c.get("responsibility") or ""
            norm.append({"_id": _id, "similarity": sim, "text": text})
        except Exception:
            continue
    if norm:
        norm.sort(key=lambda x: x["similarity"], reverse=True)
        return norm[:size]

    # Fallback: compute against responsibilities with embeddings
    from math import sqrt
    def cosine(a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(float(x) * float(y) for x, y in zip(a, b))
        na = sqrt(sum(float(x) * float(x) for x in a))
        nb = sqrt(sum(float(y) * float(y) for y in b))
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        return dot / (na * nb)

    emb = r_doc.get("embedding") or []
    scored: List[Dict[str, Any]] = []
    for can in db["responsibilities"].find({"embedding": {"$type": "array", "$ne": []}}, {"_id": 1, "responsibility": 1, "text": 1, "embedding": 1}).limit(5000):
        sim = cosine(emb, can.get("embedding") or [])
        scored.append({
            "_id": can["_id"],
            "similarity": sim,
            "text": can.get("responsibility") or can.get("text") or "",
        })
    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:size]


def auto_accept_if_high(candidates: List[Dict[str, Any]]) -> Optional[ObjectId]:
    # MVP: no auto-accept; always use LLM
    return None


def build_llm_payload(r_doc: Dict[str, Any], candidates: List[Dict[str, Any]], can_full: List[Dict[str, Any]]) -> str:
    r_text = r_doc.get("rawResponsibility", "")
    r_tools = r_doc.get("rawTools", [])
    
    # Build candidate list with similarity scores for context
    candidate_list = []
    for i, c in enumerate(can_full):
        candidate_list.append({
            "_id": str(c["_id"]),
            "text": c.get("text", ""),
            "frequency": int(c.get("frequency", 0)),
            "toolsWithFreq": c.get("toolsWithFreq", []),
            "similarity": round(c.get("similarity", 0.0), 4),
        })
    
    # Build a clear, structured prompt
    prompt = f"""You are evaluating whether a new job responsibility matches an existing canonical responsibility.

NEW RESPONSIBILITY:
"{r_text}"
Tools: {r_tools if r_tools else "None"}

CANDIDATE CANONICALS (sorted by similarity, highest first):
"""
    for i, cand in enumerate(candidate_list, 1):
        prompt += f"""
{i}. Canonical ID: {cand["_id"]}
   Text: "{cand["text"]}"
   Similarity score: {cand["similarity"]:.4f} (0.65+ indicates semantic similarity)
   Frequency: {cand["frequency"]}
   Tools: {[t.get("toolId", "") if isinstance(t, dict) else str(t) for t in cand.get("toolsWithFreq", [])]}
"""
    
    prompt += """
MATCHING CRITERIA:
- Use "exact_match" if the new responsibility is semantically equivalent to a candidate, even if wording differs slightly.
- Examples of MATCHES:
  * "Build dashboards" ↔ "Develop dashboards" (same meaning, different verb)
  * "Analyze data" ↔ "Perform data analysis" (same core action)
  * "Create reports" ↔ "Generate reports" (synonymous actions)
- Use "no_match" only if the responsibilities are truly different in purpose or scope.
- If multiple candidates match, choose the MOST GENERAL one (or highest frequency if tied).

OUTPUT REQUIREMENTS:
- Output ONLY valid JSON matching this exact schema:
{
  "decision": "exact_match" or "no_match",
  "matched_canonical_id": "the ObjectId string if exact_match, otherwise null",
  "confidence": 0.0-1.0 (how confident you are),
  "notes": "brief explanation of your decision",
  "tool_updates": [{"toolId": "ObjectId string", "action": "increment", "by": 1}],
  "candidates_considered": ["ObjectId string", "..."]
}

IMPORTANT: The similarity scores indicate semantic closeness. A score of 0.82+ means the texts are very similar - strongly consider matching unless they're clearly different."""
    
    return prompt


def call_llm(client: Any, model: str, payload: str, verbose: bool = False) -> Optional[Dict[str, Any]]:
    messages = [
        {"role": "system", "content": "You are an expert at semantic text matching. Evaluate if two responsibilities describe the same work task, even if worded differently. Respond ONLY with valid JSON - no explanations outside the JSON structure."},
        {"role": "user", "content": payload},
    ]
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
            )
            # Extract text output
            text = None
            try:
                text = resp.choices[0].message.content
            except Exception:
                pass
            if verbose:
                print("LLM raw:", (text or "<no text>"))
            if not text:
                continue
            return json.loads(text)
        except Exception as e:
            if attempt == 0:
                continue
            print(f"LLM error: {e}")
            return None
    return None


def apply_exact_match(db, r_doc: Dict[str, Any], canonical_id: ObjectId, tool_ids: List[ObjectId], top_sim: float, candidates: List[Dict[str, Any]]) -> None:
    now = datetime.now(timezone.utc)
    # Update canonical: frequency and toolsWithFreq
    db["responsibilities"].update_one(
        {"_id": canonical_id},
        {
            "$inc": {"frequency": 1},
            "$set": {"updatedAt": now},
        },
    )
    for tid in tool_ids:
        db["responsibilities"].update_one(
            {"_id": canonical_id, "toolsWithFreq.toolId": tid},
            {"$inc": {"toolsWithFreq.$.freq": 1}, "$set": {"updatedAt": now}},
        )
        db["responsibilities"].update_one(
            {"_id": canonical_id, "toolsWithFreq.toolId": {"$ne": tid}},
            {"$addToSet": {"toolsWithFreq": {"toolId": tid, "freq": 1}}, "$set": {"updatedAt": now}},
        )

    # Update job-responsibility
    candidate_ids = [
        {"_id": (str(c["_id"]) if isinstance(c["_id"], ObjectId) else str(c["_id"])), "similarity": round(float(c.get("similarity", 0.0)), 4)}
        for c in candidates
    ]
    db["job-responsibilities"].update_one(
        {"_id": r_doc["_id"]},
        {
            "$set": {
                "responsibilityId": canonical_id,
                "similarityScore": round(float(top_sim), 4),
                "isNewResponsibility": False,
                "matchedResponsibilityCandidates": candidate_ids,
                "adjudicatedAt": now,
            }
        },
    )
    print("✅ Updated canonical frequency + tools")
    print("✅ Linked job-responsibility → existing canonical")


def apply_no_match(db, r_doc: Dict[str, Any], tool_ids: List[ObjectId], top_sim: float, candidates: List[Dict[str, Any]]) -> None:
    now = datetime.now(timezone.utc)
    # Require embedding to exist from Step 2a
    emb = r_doc.get("embedding")
    if not emb:
        raise RuntimeError("Missing embedding on job-responsibility; Step 2a must populate it before 2b.")

    # Create new canonical
    tools_with_freq = [{"toolId": tid, "freq": 1} for tid in tool_ids]
    res = db["responsibilities"].insert_one({
        "responsibility": r_doc.get("rawResponsibility", ""),
        "frequency": 1,
        "toolsWithFreq": tools_with_freq,
        "embedding": emb,
        "embeddingModel": os.getenv("EMBED_MODEL", "text-embedding-3-small"),
        "createdAt": now,
        "updatedAt": now,
    })
    new_id = res.inserted_id

    # Update job-responsibility
    candidate_ids = [
        {"_id": (str(c["_id"]) if isinstance(c["_id"], ObjectId) else str(c["_id"])), "similarity": round(float(c.get("similarity", 0.0)), 4)}
        for c in candidates
    ]
    db["job-responsibilities"].update_one(
        {"_id": r_doc["_id"]},
        {
            "$set": {
                "responsibilityId": new_id,
                "similarityScore": round(float(top_sim), 4),
                "isNewResponsibility": True,
                "matchedResponsibilityCandidates": candidate_ids,
                "adjudicatedAt": now,
            }
        },
    )
    print(f"🆕 Created new canonical {str(new_id)[:8]}...")
    print("✅ Linked job-responsibility → new canonical")


def write_audit(*args, **kwargs) -> None:
    # MVP: no audit collection
    return


# ---------------------- Main ---------------------- #

def main() -> None:
    cfg = load_env()
    client = mongo_client(cfg["MONGO_URI"])
    db = client[os.getenv("DB_NAME", "mentor_me_db")]
    oa = OpenAI(api_key=cfg["OPENAI_API_KEY"])
    model = cfg["LLM_MODEL"]

    db_name = os.getenv("DB_NAME", "mentor_me_db")
    print(f"DB: {db_name}  model: {model}")

    # Fetch responsibilities requiring adjudication
    cursor = db["job-responsibilities"].find({
        "responsibilityId": {"$ne": None},               # matched by 2a
        "adjudicatedAt": {"$exists": False},             # not reviewed yet
        "similarityScore": {"$gte": cfg["MATCH_THRESHOLD"]}
    }).sort([("createdAt", 1)])

    processed = 0
    for r_doc in cursor:
        rid = r_doc["_id"]
        r_text = r_doc.get("rawResponsibility", "")
        r_tools = r_doc.get("rawTools", [])
        
        # Print separator and header
        print("─" * 44)
        print(f"🟦 Processing job-responsibility: {str(rid)[:8]}...")
        print(f'Text: "{r_text[:60]}{"..." if len(r_text) > 60 else ""}"')
        print(f"Tools: {r_tools if r_tools else '[]'}")
        
        # Select candidates
        candidates = select_candidates(cfg, db, r_doc)
        if not candidates:
            print("  No candidates; skipping (should have been new in Step 2a)")
            print("─" * 44)
            continue

        # Enrich candidate info from responsibilities
        can_full: List[Dict[str, Any]] = []
        for c in candidates:
            doc = db["responsibilities"].find_one({"_id": c["_id"]}, {"frequency": 1, "toolsWithFreq": 1, "responsibility": 1, "text": 1})
            can_full.append({
                "_id": c["_id"],
                "text": c.get("text") or (doc or {}).get("responsibility") or (doc or {}).get("text") or "",
                "frequency": int((doc or {}).get("frequency", (doc or {}).get("usageCount", 0)) or 0),
                "toolsWithFreq": (doc or {}).get("toolsWithFreq", []),
                "similarity": float(c.get("similarity", 0.0)),
            })
        
        # Print candidates
        print(f"Similarity ≥ {cfg['MATCH_THRESHOLD']:.2f} → sending to LLM...")
        for i, can in enumerate(can_full[:5], 1):
            can_text = can["text"][:50] + ("..." if len(can["text"]) > 50 else "")
            print(f'  → Candidate {i}: "{can_text}" (sim={can["similarity"]:.2f}, freq={can["frequency"]})')

        payload = build_llm_payload(r_doc, candidates, can_full)
        result = call_llm(oa, model, payload, verbose=False)
        if not result:
            print("  ❌ LLM invalid/failed; skipping")
            print("─" * 44)
            continue

        decision = (result.get("decision") or "").strip()
        matched_id_raw = result.get("matched_canonical_id")
        matched_id = None
        try:
            matched_id = ObjectId(matched_id_raw) if matched_id_raw else None
        except Exception:
            matched_id = None
        
        confidence = float(result.get("confidence", 0.0) or 0.0)

        tool_ids = resolve_tools(db, r_doc.get("rawTools", []))
        top_sim = float(candidates[0]["similarity"]) if candidates else 0.0

        if decision == "exact_match" and matched_id is not None:
            if db["responsibilities"].count_documents({"_id": matched_id}) == 0:
                print("  ❌ LLM chose non-existent canonical; skipping")
                print("─" * 44)
                continue
            print(f'🤖 LLM Decision: exact_match → canonical {str(matched_id)[:8]}...  (confidence: {confidence:.2f})')
            apply_exact_match(db, r_doc, matched_id, tool_ids, top_sim, candidates)
        elif decision == "no_match":
            print("🤖 LLM Decision: no_match")
            apply_no_match(db, r_doc, tool_ids, top_sim, candidates)
        else:
            print(f"  ❌ LLM decision invalid ({decision}); skipping")
            print("─" * 44)
            continue

        print("─" * 44)
        processed += 1

    print(f"🎯 Done. Total processed: {processed} responsibilities.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user")
        sys.exit(130)
    except Exception as e:
        if "-v" in sys.argv or "--verbose" in sys.argv:
            import traceback
            traceback.print_exc()
        else:
            print(f"Unexpected error: {type(e).__name__}: {e}")
        sys.exit(1)


