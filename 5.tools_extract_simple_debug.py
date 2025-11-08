#!/usr/bin/env python3
"""
Simple Debug Script for Tool Extraction (CI safe, Option A "process-once")

MVP that extracts tools from job-responsibilities using LLM,
lowercases them, and updates tools, job-responsibilities, and responsibilities.
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError, DuplicateKeyError
    from pymongo.collation import Collation
    from bson import ObjectId
    import certifi
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install: pip install pymongo certifi python-dotenv openai")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from openai import OpenAI
except ImportError:
    print("Error: openai package not installed. pip install openai")
    sys.exit(1)

# ---------- Collation (case-insensitive) ----------
CI_COLLATION = Collation(locale="en", strength=2)  # case-insensitive


def load_env_file():
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists() and load_dotenv:
        load_dotenv(env_file)
    fallback_env = Path(__file__).parent.parent / "Project files" / "db.env"
    if fallback_env.exists() and load_dotenv:
        load_dotenv(fallback_env)


def connect(uri: str) -> MongoClient:
    try:
        client = MongoClient(uri, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=15000)
        client.admin.command("ping")
        print("✅ Connected to MongoDB")
        return client
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        print(f"❌ Mongo connection error: {type(e).__name__}: {e}")
        sys.exit(5)
    except Exception as e:
        print(f"❌ MongoDB error: {type(e).__name__}: {e}")
        sys.exit(5)


def ensure_indexes(db):
    """Create a single CI unique index on tools.tool. Remove legacy name indexes."""
    try:
        tools = db["tools"]

        # Drop conflicting indexes
        try:
            for ix in tools.list_indexes():
                keys = list(ix["key"].keys())
                nm = ix.get("name", "")
                if keys in (["tool"], ["name"]) or nm.startswith(("tool_", "name_", "uniq_tool", "uniq_name")):
                    try:
                        tools.drop_index(nm)
                    except Exception:
                        pass
        except Exception:
            pass

        # Create canonical unique index on tool with CI collation
        # Note: do not use $ne: "" with collation. Keep only exists/type.
        tools.create_index(
            [("tool", 1)],
            name="uniq_tool_ci",
            unique=True,
            collation=CI_COLLATION,
            partialFilterExpression={"tool": {"$exists": True, "$type": "string"}},
        )
        print("✅ Indexes ensured")
    except Exception as e:
        print(f"⚠️  Index creation warning: {e}")


def extract_tools_llm(client: OpenAI, model: str, responsibility_text: str) -> List[str]:
    """Extract tools from a responsibility using LLM."""
    prompt = (
        "Extract explicit tools, languages, frameworks, databases, or cloud services from the text. "
        "Ignore generic phrases like 'reporting tools', 'technology stack', 'data tools', or 'analytics platforms' "
        "unless a proper product name is present. Return JSON strictly as {\"tools\": [\"...\"]} with unique items."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert information extractor. Return JSON only."},
                {"role": "user", "content": f"{prompt}\n\nResponsibility:\n{responsibility_text}\n\nJSON:"}
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        content = resp.choices[0].message.content or ""
        data = json.loads(content)
        tools = data.get("tools", [])
        if isinstance(tools, list):
            return [str(t).strip() for t in tools if t and str(t).strip()]
        return []
    except Exception:
        return []


def upsert_tool_lowercase(db, tool_name: str) -> Optional[ObjectId]:
    """Upsert a tool by lowercase name using CI reads and CI unique index on tool."""
    if not tool_name or not isinstance(tool_name, str):
        return None

    t = tool_name.lower().strip()
    if not t:
        return None

    tools = db["tools"]

    # Case-insensitive read to match index
    existing = tools.find_one({"tool": t}, {"_id": 1}, collation=CI_COLLATION)
    if existing:
        return existing["_id"]

    try:
        # Dual write name during migration safety. Remove "name" later if not needed.
        res = tools.insert_one({"tool": t, "name": t})
        return res.inserted_id
    except DuplicateKeyError:
        # Either someone inserted simultaneously or an old name index tripped
        doc = tools.find_one({"tool": t}, {"_id": 1}, collation=CI_COLLATION) \
           or tools.find_one({"name": t}, {"_id": 1}, collation=CI_COLLATION)
        return doc["_id"] if doc else None
    except Exception as e:
        print(f"    ⚠️  Error upserting tool '{t}': {type(e).__name__}: {e}")
        return None


def update_responsibility_tools(db, responsibility_id: ObjectId, tool_ids: List[ObjectId]):
    """Increment responsibility.toolsWithFreq by tool_ids."""
    if not responsibility_id or not tool_ids:
        return

    resp_coll = db["responsibilities"]
    resp = resp_coll.find_one({"_id": responsibility_id}, {"toolsWithFreq": 1})
    if not resp:
        return

    tools_with_freq = resp.get("toolsWithFreq", [])
    freq_map: Dict[ObjectId, int] = {}
    for item in tools_with_freq:
        tid = item.get("toolId")
        if tid:
            freq_map[tid] = int(item.get("freq", 0))

    for tid in tool_ids:
        freq_map[tid] = freq_map.get(tid, 0) + 1

    updated = [{"toolId": k, "freq": v} for k, v in freq_map.items()]

    resp_coll.update_one({"_id": responsibility_id}, {"$set": {"toolsWithFreq": updated}})


GENERIC_BAD = {"reporting tools", "technology stack", "data tools", "analytics platforms", "reporting platform"}


def main():
    load_env_file()

    mongodb_uri = os.getenv("MONGODB_URI") or os.getenv("MONGO_URI")
    db_name = os.getenv("DB_NAME", "mentor_me_db")
    openai_key = os.getenv("OPENAI_API_KEY")
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    if not mongodb_uri:
        print("❌ Error: MONGODB_URI or MONGO_URI is required")
        sys.exit(1)
    if not openai_key:
        print("❌ Error: OPENAI_API_KEY is required")
        sys.exit(1)

    client = connect(mongodb_uri)
    db = client[db_name]
    ai = OpenAI(api_key=openai_key)

    print(f"📊 DB: {db_name} | Model: {llm_model}")
    print("─" * 50)

    ensure_indexes(db)

    job_resp = db["job-responsibilities"]

    # ----- Option A: process only NEW documents -----
    # Only pick rows not yet processed
    all_rows = list(job_resp.find({
        "$or": [
            {"toolsProcessed": {"$exists": False}},
            {"toolsProcessed": {"$ne": True}}
        ]
    }))
    total = len(all_rows)
    print(f"Found {total} job-responsibilities to process\n")

    processed = 0
    tools_inserted = 0
    tools_updated = 0

    for jr in all_rows:
        jr_id = jr["_id"]
        raw_resp = jr.get("rawResponsibility", "")
        responsibility_id = jr.get("responsibilityId")

        if not raw_resp:
            # Still mark as processed to avoid re-reading empties forever
            job_resp.update_one(
                {"_id": jr_id},
                {"$set": {"rawTools": [], "tools": [], "toolsProcessed": True, "toolsProcessedAt": datetime.utcnow()}}
            )
            processed += 1
            continue

        raw_tools = extract_tools_llm(ai, llm_model, raw_resp)

        # normalize and filter junk, unique
        tools_lower: List[str] = []
        seen = set()
        for t in (x.lower().strip() for x in raw_tools):
            if not t or t in GENERIC_BAD:
                continue
            if t not in seen:
                seen.add(t)
                tools_lower.append(t)

        # ---- Print ONLY when we have at least one tool ----
        if tools_lower and processed < 20:
            print(f"Responsibility: {raw_resp[:80]}...")
            print(f"Raw Tools (LLM): {raw_tools}")
            print(f"Tools (lowercased): {tools_lower}")
            print(f"Count before → after: {len(raw_tools)} → {len(tools_lower)}")

        tool_ids: List[ObjectId] = []
        inserted_tools = []
        existing_tools = []
        failed_tools = []

        for t in tools_lower:
            existing_before = db["tools"].find_one({"tool": t}, {"_id": 1}, collation=CI_COLLATION)
            tid = upsert_tool_lowercase(db, t)
            if tid:
                tool_ids.append(tid)
                if not existing_before:
                    tools_inserted += 1
                    inserted_tools.append(t)
                else:
                    tools_updated += 1
                    existing_tools.append(t)
            else:
                failed_tools.append(t)

        # Print confirmations only if tools present
        if tools_lower and processed < 20:
            if inserted_tools:
                print(f"  ✅ Inserted into tools collection: {inserted_tools}")
            if existing_tools:
                print(f"  ℹ️  Already existed in tools collection: {existing_tools}")
            if failed_tools:
                print(f"  ❌ Failed to upsert: {failed_tools}")
            print(f"  📝 Stored {len(tool_ids)} tool ObjectIds in job-responsibilities\n")

        # Update job-responsibilities (mark processed)
        job_resp.update_one(
            {"_id": jr_id},
            {"$set": {
                "rawTools": raw_tools,
                "tools": tool_ids,
                "toolsProcessed": True,
                "toolsProcessedAt": datetime.utcnow()
            }}
        )

        # Update responsibilities if responsibilityId exists
        if responsibility_id and tool_ids:
            update_responsibility_tools(db, responsibility_id, tool_ids)

        processed += 1
        if processed % 10 == 0:
            print(f"  Progress: {processed}/{total} processed...")

    print(f"\n✅ Processed {processed} responsibilities")
    print(f"   Tools inserted: {tools_inserted}")
    print(f"   Tools updated: {tools_updated}")

    # Summary: total unique tools and top 5 by responsibility freq
    tools_coll = db["tools"]
    total_tools = tools_coll.count_documents({})
    print(f"\nTotal unique tools in DB: {total_tools}")

    resp_coll = db["responsibilities"]
    pipeline = [
        {"$unwind": {"path": "$toolsWithFreq", "preserveNullAndEmptyArrays": False}},
        {"$group": {"_id": "$toolsWithFreq.toolId", "total_freq": {"$sum": "$toolsWithFreq.freq"}}},
        {"$sort": {"total_freq": -1}},
        {"$limit": 5},
    ]
    top_tools = list(resp_coll.aggregate(pipeline))
    if top_tools:
        print("\nExample top 5 tools with counts:")
        for i, item in enumerate(top_tools, 1):
            tool_id = item["_id"]
            freq = item["total_freq"]
            tool_doc = tools_coll.find_one({"_id": tool_id}, {"tool": 1})
            tool_name = tool_doc.get("tool", "Unknown") if tool_doc else f"ID: {tool_id}"
            print(f"  {i}. {tool_name}: {freq}")

    print("\n✅ Done. Processed {} responsibilities. Inserted/updated {} tools.".format(
        processed, tools_inserted + tools_updated
    ))

    client.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Cancelled by user")
        sys.exit(130)
    except Exception as e:
        print(f"❌ Unexpected error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
