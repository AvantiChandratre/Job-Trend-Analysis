#!/usr/bin/env python3
"""
Match job responsibilities to canonical responsibilities using vector embeddings.

Pure vector matching: no LLM adjudication, only embeddings and cosine similarity.
Embeds and matches in one pass, creates new canonicals as needed.
"""

import os
import sys
import re
import argparse
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime, timezone
from pathlib import Path

try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
    from bson import ObjectId
    import certifi
except ImportError as e:
    print(f"Missing required dependency: {e}")
    print("Please install requirements: pip install -r requirements.txt")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# Tool names to remove from text before embedding
TOOL_TOKENS = [
    "sql", "python", "r", "power bi", "tableau", "excel", "snowflake",
    "bigquery", "dbt", "airflow", "spark", "azure", "aws", "gcp",
    "docker", "kubernetes", "git"
]


def load_env_file() -> None:
    """Load .env from repo root if present."""
    if load_dotenv:
        env_file = Path(__file__).parent.parent / ".env"
        if env_file.exists():
            load_dotenv(env_file)
        else:
            load_dotenv()


def connect_to_mongodb(uri: str) -> MongoClient:
    """Connect to MongoDB with TLS and ping."""
    try:
        client = MongoClient(uri, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=15000)
        client.admin.command("ping")
        print("Connected to MongoDB")
        return client
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        print(f"MongoDB connection error: {type(e).__name__}: {e}")
        print("Tip: Check firewall settings or VPN connection")
        sys.exit(5)
    except Exception as e:
        print(f"MongoDB connection error: {type(e).__name__}: {e}")
        sys.exit(5)


def normalize_text_for_embedding(text: str) -> str:
    """Normalize text: lowercase, remove tool names, collapse spaces."""
    if not text:
        return ""
    t = text.lower()
    # Remove tool tokens (word boundaries)
    for token in TOOL_TOKENS:
        t = re.sub(rf"\b{re.escape(token)}\b", " ", t, flags=re.IGNORECASE)
    # Collapse whitespace
    t = re.sub(r"[\t\r\f]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def get_embedding(client: Any, text: str, model: str) -> List[float]:
    """Get embedding from OpenAI API."""
    try:
        response = client.embeddings.create(model=model, input=text)
        return response.data[0].embedding
    except Exception as e:
        raise RuntimeError(f"Embedding API error: {e}")


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity with zero norm guards."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for i in range(len(a)):
        ai = float(a[i])
        bi = float(b[i])
        dot += ai * bi
        norm_a += ai * ai
        norm_b += bi * bi
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))


def load_canonicals(db, model: str) -> Tuple[List[Dict[str, Any]], int]:
    """
    Load all canonicals for the given embedding model.
    Returns: (canonicals list, count of other-model canonicals)
    """
    canonicals = list(db["responsibilities"].find({
        "embeddingModel": model,
        "embedding": {"$type": "array", "$ne": []},
    }, {"_id": 1, "responsibility": 1, "text": 1, "embedding": 1}))
    
    other_count = db["responsibilities"].count_documents({
        "$or": [
            {"embeddingModel": {"$ne": model}},
            {"embeddingModel": {"$exists": False}},
        ],
        "embedding": {"$type": "array", "$ne": []},
    })
    
    return canonicals, other_count


def find_top_candidates(
    query_vec: List[float],
    canonicals: List[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Score against all canonicals and return top-k by similarity (no threshold)."""
    scored: List[Dict[str, Any]] = []
    for canon in canonicals:
        vec = canon.get("embedding")
        if not vec:
            continue
        sim = cosine_similarity(query_vec, vec)
        scored.append({
            "_id": canon["_id"],
            "text": canon.get("responsibility") or canon.get("text") or "",
            "similarity": sim,
        })
    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:max(0, top_k)]


def upsert_canonical(db, text: str, embedding: List[float], model: str, dry_run: bool) -> Optional[ObjectId]:
    """Create a new canonical responsibility with full schema fields."""
    if dry_run:
        return None

    now = datetime.now(timezone.utc)
    doc = {
        "responsibility": text,          # use the canonical field name
        "frequency": 1,                  # start at 1 for a brand new canonical
        "toolsWithFreq": [],             # empty list at creation time
        "embedding": embedding,
        "embeddingModel": model,
        "createdAt": now,
        "updatedAt": now,
    }
    result = db["responsibilities"].insert_one(doc)
    return result.inserted_id


def update_job_responsibility(
    collection,
    doc_id: ObjectId,
    responsibility_id: Optional[ObjectId],
    similarity_score: float,
    is_new: bool,
    candidates: List[Dict[str, Any]],
    embedding: List[float],
    embedding_model: str,
    dry_run: bool
) -> None:
    """Update job-responsibility with match results."""
    if dry_run:
        return
    
    now = datetime.now(timezone.utc)
    update_doc = {
        "responsibilityId": responsibility_id,
        "similarityScore": round(similarity_score, 4),
        "isNewResponsibility": is_new,
        "matchedResponsibilityCandidates": [
            {"_id": c["_id"], "text": c["text"], "similarity": round(c["similarity"], 4)}
            for c in candidates
        ],
        "embedding": embedding,
        "embeddingModel": embedding_model,
        "embeddingAt": now,
    }
    
    collection.update_one({"_id": doc_id}, {"$set": update_doc})


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Match job responsibilities to canonicals using vector embeddings"
    )
    parser.add_argument("--job-id", help="Filter by specific job ObjectId")
    parser.add_argument("--limit", type=int, default=200, help="Max job-responsibilities to process")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k candidates to keep")
    parser.add_argument("--min-sim", type=float, default=0.65, help="Minimum similarity threshold")
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    args = parser.parse_args()
    
    # Load environment
    load_env_file()
    
    mongodb_uri = os.getenv("MONGODB_URI") or os.getenv("MONGO_URI")
    if not mongodb_uri:
        print("Error: MONGODB_URI or MONGO_URI environment variable is required", file=sys.stderr)
        sys.exit(1)
    
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        print("Error: OPENAI_API_KEY environment variable is required", file=sys.stderr)
        sys.exit(1)
    
    if OpenAI is None:
        print("Error: openai package not installed. pip install openai", file=sys.stderr)
        sys.exit(1)
    
    # Default DB name
    db_name = os.getenv("DB_NAME", "mentor_me_db")
    embed_model = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    
    print("────────────────────────────────────────────────")
    print("🔎 Embedding Matcher – START")
    print(f"DB: {db_name}")
    print(f"Model: {embed_model}")
    print(f"Top-K: {args.top_k} | Limit: {args.limit} | Dry-run: {args.dry_run} | Debug: {args.debug}")
    print(f"📏 Matching threshold (min-sim): {args.min_sim:.2f}")
    print("────────────────────────────────────────────────")
    
    # Connect to MongoDB
    client = connect_to_mongodb(mongodb_uri)
    
    try:
        db = client[db_name]
        job_resp_coll = db["job-responsibilities"]
        resp_coll = db["responsibilities"]
        
        # Initialize OpenAI client
        openai_client = OpenAI(api_key=openai_key)
        
        # Load canonicals
        canonicals, other_count = load_canonicals(db, embed_model)
        
        if len(canonicals) == 0:
            print("Warning: No canonicals found for model. First run - will create new canonicals.")
        if other_count > 0:
            print(f"Note: {other_count} canonicals exist with different embedding models (ignored)")
        
        print(f"Database: {db_name}")
        print(f"Model: {embed_model}")
        print(f"Canonicals loaded: {len(canonicals)}")
        print(f"➡ Using threshold: {args.min_sim:.2f}")
        print(f"➡ Will keep top-k candidates: {args.top_k}")
        
        # Build query filter
        filter_query: Dict[str, Any] = {"responsibilityId": None}
        if args.job_id:
            try:
                filter_query["jobId"] = ObjectId(args.job_id)
            except Exception:
                print(f"Error: Invalid --job-id ObjectId: {args.job_id}", file=sys.stderr)
                sys.exit(2)
        
        total_to_process = job_resp_coll.count_documents(filter_query)
        print(f"Job-responsibilities to process: {total_to_process}")
        
        # Fetch documents to process
        cursor = job_resp_coll.find(filter_query).sort([("createdAt", 1)]).limit(args.limit)
        
        processed = 0
        matched = 0
        created = 0
        above_threshold = 0
        debug_shown = 0
        
        for doc in cursor:
            doc_id = doc["_id"]
            raw_resp = doc.get("rawResponsibility", "")
            
            if not raw_resp:
                # Empty responsibility - skip processing
                continue
            
            # Normalize text
            normalized = normalize_text_for_embedding(raw_resp)
            if not normalized:
                continue
            
            # Generate embedding
            try:
                embedding = get_embedding(openai_client, normalized, embed_model)
            except Exception as e:
                print(f"Embedding error for {doc_id}: {e}")
                continue
            
            # Find top-k candidates across all canonicals
            candidates = find_top_candidates(embedding, canonicals, args.top_k)
            best_sim = candidates[0]["similarity"] if candidates else 0.0
            
            if best_sim >= args.min_sim:
                above_threshold += 1
            
            # Optional one-line progress when debug is enabled
            if args.debug:
                print(f"  • Best similarity: {best_sim:.4f} (>= {args.min_sim:.2f}? {'yes' if best_sim >= args.min_sim else 'no'})")
            
            if candidates and best_sim >= args.min_sim:
                # Match to existing canonical
                best = candidates[0]
                matched_id = best["_id"]
                similarity = best_sim
                update_job_responsibility(
                    job_resp_coll,
                    doc_id,
                    matched_id,
                    similarity,
                    False,  # is_new
                    [{"_id": c["_id"], "text": c["text"], "similarity": c["similarity"]} for c in candidates],
                    embedding,
                    embed_model,
                    args.dry_run,
                )
                matched += 1
                if args.debug and debug_shown < 3:
                    text_preview = (best.get("text") or best.get("responsibility") or "")[:80]
                    if len(text_preview) == 80:
                        text_preview += "..."
                    print(f"[MATCH] sim={similarity:.4f} → existing canonical \"{text_preview}\"")
                    debug_shown += 1
            else:
                # Create new canonical, but still store the computed best similarity
                new_canon_id = upsert_canonical(db, normalized, embedding, embed_model, args.dry_run)
                if new_canon_id is not None:
                    canonicals.append({"_id": new_canon_id, "responsibility": normalized, "embedding": embedding})
                update_job_responsibility(
                    job_resp_coll,
                    doc_id,
                    new_canon_id,
                    best_sim,
                    True,  # is_new
                    [{"_id": c["_id"], "text": c["text"], "similarity": c["similarity"]} for c in candidates],
                    embedding,
                    embed_model,
                    args.dry_run,
                )
                created += 1
                if args.debug and debug_shown < 3:
                    text_preview = normalized[:80] + ("..." if len(normalized) > 80 else "")
                    print(f"[NEW] sim={best_sim:.4f} → created new canonical \"{text_preview}\"")
                    debug_shown += 1
            
            processed += 1
        
        # Summary
        print("────────────────────────────────────────────────")
        print("📊 Summary")
        print(f"  Threshold used: {args.min_sim:.2f}")
        print(f"  Processed: {processed}")
        print(f"  ≥ Threshold: {above_threshold} ({(above_threshold / processed * 100.0 if processed else 0):.1f}%)")
        print(f"  Matched: {matched}")
        print(f"  Created new: {created}")
        print("✅ Matching complete.")
        print("────────────────────────────────────────────────")
        
    finally:
        client.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        sys.exit(130)
    except Exception as e:
        if "--debug" in sys.argv:
            import traceback
            traceback.print_exc()
        else:
            print(f"Unexpected error: {type(e).__name__}: {e}")
        sys.exit(1)
