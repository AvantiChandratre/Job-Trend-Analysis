#!/usr/bin/env python3
"""
Job Responsibilities Extractor Script

Extracts responsibilities and tools from job descriptions in MongoDB.

Usage:
python Scripts/extract_job_responsibilities.py
python Scripts/extract_job_responsibilities.py --job-id=<oid>
python Scripts/extract_job_responsibilities.py --dry-run --limit=10
"""

import os
import sys
import re
import argparse
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError, DuplicateKeyError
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

# Tool lexicon for exact string matching (case-insensitive)
TOOL_LEXICON = [
    "SQL", "Python", "R", "Power BI", "Tableau", "Excel", "Snowflake",
    "BigQuery", "dbt", "Airflow", "Spark", "Azure", "AWS", "GCP",
    "Docker", "Kubernetes", "Git"
]

# Boilerplate patterns to remove
BOILERPLATE_PATTERNS = [
    r'^Apply$', r'^Equal Opportunity$', r'^EEO$', r'^Profile insights$',
    r'^Benefits$', r'^Compensation$', r'^Job details$', r'^Summary$',
    r'^Required:$', r'^Preferred:$', r'^Optional:$'
]


def load_env_file():
    """Load environment variables from .env file if it exists."""
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists() and load_dotenv:
        load_dotenv(env_file)


def connect_to_mongodb(uri: str) -> MongoClient:
    """Connect to MongoDB with proper error handling."""
    try:
        client = MongoClient(uri, tlsCAFile=certifi.where())
        client.admin.command('ping')
        print("Connected to MongoDB")
        return client
    except ConnectionFailure as e:
        print(f"MongoDB connection failed: {type(e).__name__}: {e}")
        print("Tip: Check firewall settings or VPN connection")
        sys.exit(5)
    except ServerSelectionTimeoutError as e:
        print(f"MongoDB connection timeout: {type(e).__name__}: {e}")
        print("Tip: Check firewall settings or VPN connection")
        sys.exit(5)
    except Exception as e:
        print(f"MongoDB connection error: {type(e).__name__}: {e}")
        print("Tip: Check firewall settings or VPN connection")
        sys.exit(5)


def clean_job_text(text: str) -> str:
    """Clean job text by removing HTML, normalizing bullets, and removing boilerplate."""
    if not text:
        return ""
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Normalize bullets to lines starting with -
    text = re.sub(r'^[\s]*[•*]\s*', '- ', text, flags=re.MULTILINE)
    
    # Collapse multiple spaces to one, preserve \n
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n[ \t]+', '\n', text)
    
    # Remove boilerplate lines
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Check if line matches boilerplate patterns
        is_boilerplate = False
        for pattern in BOILERPLATE_PATTERNS:
            if re.match(pattern, line, re.IGNORECASE):
                is_boilerplate = True
                break
        
        if not is_boilerplate:
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def normalize_tools(names: List[str]) -> List[str]:
    """Normalize tool names and map variants."""
    if not names:
        return []
    
    # Tool mapping for variants
    tool_mapping = {
        'powerbi': 'Power BI',
        'ms excel': 'Excel',
        'microsoft excel': 'Excel',
        'postgres': 'PostgreSQL',
        'postgresql': 'PostgreSQL',
        'mysql': 'MySQL',
        'mongodb': 'MongoDB',
        'sql': 'SQL',
        'python': 'Python',
        'excel': 'Excel',
        'power bi': 'Power BI',
        'tableau': 'Tableau',
        'r': 'R',
        'dbt': 'dbt',
        'airflow': 'Airflow',
        'snowflake': 'Snowflake',
        'bigquery': 'BigQuery',
        'spark': 'Spark',
        'git': 'Git',
        'docker': 'Docker',
        'kubernetes': 'Kubernetes',
        'aws': 'AWS',
        'azure': 'Azure',
        'gcp': 'GCP'
    }
    
    normalized = []
    seen = set()
    
    for name in names:
        normalized_name = tool_mapping.get(name.lower(), name)
        if normalized_name not in seen:
            normalized.append(normalized_name)
            seen.add(normalized_name)
    
    return normalized


def extract_responsibilities_and_tools(text: str, tool_lexicon: List[str]) -> List[Dict[str, Any]]:
    """Extract responsibilities and tools from job text."""
    if not text:
        return []
    
    items = []
    lines = text.split('\n')
    
    # Look for responsibility sections
    responsibility_sections = []
    current_section = []
    in_responsibility_section = False
    
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
            
        # Check if this line starts a responsibility section
        if re.match(r'^(Responsibilities|What you will do|Key responsibilities|Duties|Role):?$', line, re.IGNORECASE):
            if current_section:
                responsibility_sections.append('\n'.join(current_section))
            current_section = []
            in_responsibility_section = True
            continue
        
        # Check if we're in a responsibility section and hit another major heading
        if in_responsibility_section and re.match(r'^[A-Z][a-z]+:?$', line) and len(line) < 50:
            if current_section:
                responsibility_sections.append('\n'.join(current_section))
            current_section = []
            in_responsibility_section = False
            continue
            
        if in_responsibility_section:
            current_section.append(line)
    
    # Add the last section if we were in one
    if current_section:
        responsibility_sections.append('\n'.join(current_section))
    
    # If no responsibility sections found, use all lines
    if not responsibility_sections:
        responsibility_sections = [text]
    
    # Process each section
    for section in responsibility_sections:
        section_lines = section.split('\n')
        
        for line in section_lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip junk fragments
            if len(line) < 5:  # Skip lines < 5 chars per requirement
                continue
            
            if line.endswith(','):  # Skip lines ending with comma
                continue
            
            # Skip lines without verb-like tokens
            verb_pattern = r"\b(analyze|build|create|design|develop|drive|ensure|evaluate|implement|manage|model|optimi[sz]e|partner|present|report|run|track|work)\b"
            if not re.search(verb_pattern, line, re.IGNORECASE):
                continue
            
            # Look for bullet points / numbering
            if re.match(r'^[\-\*•–—]\s+', line):
                line = re.sub(r'^[\-\*•–—]\s+', '', line)
            elif re.match(r'^(\d+[\)\.]\s+)', line):
                line = line[2:]  # Remove bullet
                line = re.sub(r'^(\d+[\)\.]\s+)', '', line)
            
            # Skip if line is too short or too long
            if len(line) < 8 or len(line) > 200:
                continue
            
            # Check if line looks like an actionable sentence
            if not (re.match(r'^[A-Za-z]', line) or ' and ' in line.lower() or ';' in line):
                continue
            
            # Extract tools from this line
            tools = []
            line_lower = line.lower()
            for tool in tool_lexicon:
                if re.search(r'\b' + re.escape(tool.lower()) + r'\b', line_lower):
                    tools.append(tool)
            
            # Normalize tools
            tools = normalize_tools(tools)
            
            # Handle lines with multiple actions joined by 'and' or ';'
            if ' and ' in line.lower() and len(line) > 50:
                # Try to split on 'and' if both parts look like actions
                parts = re.split(r'\s+and\s+', line, maxsplit=1)
                if len(parts) == 2 and len(parts[0]) > 10 and len(parts[1]) > 10:
                    for part in parts:
                        part = part.strip()
                        if len(part) >= 8 and len(part) <= 200:
                            part_tools = []
                            part_lower = part.lower()
                            for tool in tool_lexicon:
                                if re.search(r'\b' + re.escape(tool.lower()) + r'\b', part_lower):
                                    part_tools.append(tool)
                            part_tools = normalize_tools(part_tools)
                            
                            items.append({
                                "responsibility": part.strip().rstrip(' .;'),
                                "tools": part_tools
                            })
                    continue
            
            # Add the single responsibility
            items.append({
                "responsibility": line.strip().rstrip(' .;'),
                "tools": tools
            })
    
    return items


def validate_job_for_extraction(job: Dict[str, Any], cleaned_text: str, items: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Validate job for extraction."""
    errors = []
    
    if "_id" not in job:
        errors.append("Missing _id field")
    
    if not cleaned_text:
        errors.append("Empty cleaned text")
    
    if not items:
        errors.append("No responsibilities extracted")
    
    return len(errors) == 0, errors


def ensure_unique_index(collection) -> None:
    """Ensure unique compound index on (jobId, rawResponsibility)."""
    try:
        collection.create_index([("jobId", 1), ("rawResponsibility", 1)], unique=True, name="uniq_job_resp")
    except Exception:
        pass


def map_tools_to_ids(raw_tools: List[str], tools_coll) -> List[ObjectId]:
    """Map tool names to ObjectIds by case-insensitive exact match on tools.name."""
    mapped: List[ObjectId] = []
    seen = set()
    for name in raw_tools:
        try:
            doc = tools_coll.find_one({"name": {"$regex": f"^{re.escape(name)}$", "$options": "i"}}, {"_id": 1})
            if doc and doc["_id"] not in seen:
                mapped.append(doc["_id"])
                seen.add(doc["_id"])
        except Exception:
            continue
    return mapped


def insert_job_responsibilities(job_id: ObjectId, items: List[Dict[str, Any]], collection, tools_coll) -> Tuple[int, int]:
    """Insert job responsibilities; return (inserted, skipped_dups)."""
    inserted = 0
    skipped = 0
    for item in items:
        doc = {
            "jobId": job_id,
            "rawResponsibility": item["responsibility"],
            "rawTools": item["tools"],
            "tools": map_tools_to_ids(item["tools"], tools_coll),
            "responsibilityId": None,
            "coreJobId": None,
            "similarityScore": 0.0,
            "isNewResponsibility": True,
            "matchedResponsibilityCandidates": [],
            "createdAt": datetime.now(timezone.utc),
        }
        try:
            collection.insert_one(doc)
            inserted += 1
            if inserted % 10 == 0 and inserted > 0:
                print(f"    …progress: inserted {inserted}, skipped {skipped} so far")
        except DuplicateKeyError:
            skipped += 1
        except Exception as e:
            print(f"    insert failed for line: {item['responsibility'][:60]}... -> {e}")
    return inserted, skipped


def process_single_job(job_id: str, db, jobs_coll, job_resp_coll, tools_coll, dry_run: bool = False, debug: bool = False) -> Tuple[int, int]:
    """Process a single job by ID."""
    try:
        job = jobs_coll.find_one({"_id": ObjectId(job_id)})
        if not job:
            print(f"Job {job_id} not found")
            return 0, 0
        
        print(f"Processing job {job_id}: {job.get('title', 'Unknown')} at {job.get('company', 'Unknown')}")
        
        # Clean the job text
        cleaned_text = clean_job_text(job.get("rawEmail", ""))
        print(f"  • Cleaned text length: {len(cleaned_text)} chars")
        
        # Extract responsibilities and tools
        items = extract_responsibilities_and_tools(cleaned_text, TOOL_LEXICON)
        print(f"  • Extracted responsibilities: {len(items)}")
        
        # Validate
        is_valid, errors = validate_job_for_extraction(job, cleaned_text, items)
        if not is_valid:
            print(f"  Validation failed: {', '.join(errors)}")
            return 0, 0
        
        # Check if already processed
        # Note: already_processed function not defined - skipping check
        
        if debug:
            print(f"  Extracted {len(items)} responsibilities (showing up to 5):")
            for i, item in enumerate(items[:5]):
                tools_str = ", ".join(item["tools"]) if item["tools"] else "None"
                print(f"    {i+1}. {item['responsibility'][:100]}{'...' if len(item['responsibility']) > 100 else ''}")
                print(f"       Tools: {tools_str}")
        
        # Insert if not dry run
        if not dry_run:
            ensure_unique_index(job_resp_coll)
            ins, sk = insert_job_responsibilities(job["_id"], items, job_resp_coll, tools_coll)
            print(f"  Inserted {ins}, Skipped (dup): {sk}")
            print("  ✓ Done with this job.\n")
            return 1, ins
        else:
            print(f"  DRY RUN: Would insert {len(items)} responsibilities")
            print("  ✓ Done with this job.\n")
            return 1, len(items)
            
    except Exception as e:
        print(f"Error processing job {job_id}: {e}")
        return 0, 0


def process_batch_jobs(jobs_coll, job_resp_coll, tools_coll, limit: int = 5, dry_run: bool = False, debug: bool = False) -> Tuple[int, int]:
    """Process the N most recent jobs by receivedAt desc that have a rawEmail."""
    # Fetch recent jobs
    cursor = jobs_coll.find({"rawEmail": {"$exists": True, "$ne": ""}}).sort([("receivedAt", -1)]).limit(limit)
    jobs = list(cursor)
    print(f"Found {len(jobs)} recent jobs to process")
    print("────────────────────────────────────────────────")

    ensure_unique_index(job_resp_coll)

    jobs_processed = 0
    total_inserted = 0
    for job in jobs:
        print(f"Processing job {job['_id']}: {job.get('title','Unknown')} at {job.get('company','Unknown')} ({job.get('location','')})")
        print(f"  • Job location: {job.get('location','N/A')}")
        cleaned_text = clean_job_text(job.get("rawEmail", ""))
        print(f"  • Cleaned text length: {len(cleaned_text)} chars")
        items = extract_responsibilities_and_tools(cleaned_text, TOOL_LEXICON)
        print(f"  • Extracted responsibilities: {len(items)}")
        is_valid, errors = validate_job_for_extraction(job, cleaned_text, items)
        if not is_valid:
            if not cleaned_text:
                print("  Warning: job has no rawEmail; skipping")
            else:
                print(f"  Validation failed: {', '.join(errors)}")
            continue
        if debug:
            print(f"  Extracted {len(items)} responsibilities (showing up to 5):")
            for i, item in enumerate(items[:5]):
                tools_str = ", ".join(item["tools"]) if item["tools"] else "None"
                print(f"    {i+1}. {item['responsibility'][:100]}{'...' if len(item['responsibility']) > 100 else ''}")
                print(f"       Tools: {tools_str}")

        if not dry_run:
            ins, sk = insert_job_responsibilities(job["_id"], items, job_resp_coll, tools_coll)
            print(f"  Inserted: {ins}, Skipped (dup): {sk}")
            total_inserted += ins
        else:
            print(f"  DRY RUN: Would insert {len(items)} responsibilities")
            total_inserted += len(items)
        print("────────────────────────────────────────────────")
        jobs_processed += 1

    return jobs_processed, total_inserted


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Extract job responsibilities and tools from MongoDB")
    parser.add_argument("--job-id", help="Process specific job by ObjectId")
    parser.add_argument("--limit", type=int, default=5, help="Number of recent jobs to process when no job-id")
    parser.add_argument("--dry-run", action="store_true", help="Preview without inserting")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    args = parser.parse_args()
    
    # Load environment variables
    load_env_file()
    
    # Get MongoDB configuration
    mongodb_uri = os.getenv("MONGODB_URI") or os.getenv("MONGO_URI")
    if not mongodb_uri:
        print("Error: MONGODB_URI or MONGO_URI environment variable is required")
        sys.exit(1)
    
    db_name = os.getenv("DB_NAME", "mentor_me_db")
    jobs_coll_name = os.getenv("JOBS_COLL", "jobs")
    job_resp_coll_name = os.getenv("JOB_RESP_COLL", "job-responsibilities")
    tools_coll_name = os.getenv("TOOLS_COLL", "tools")
    
    print(f"Current working directory: {Path.cwd()}")
    print(f"Database: {db_name}")
    print(f"Dry run: {args.dry_run}")
    
    # Connect to MongoDB
    client = connect_to_mongodb(mongodb_uri)
    
    print("────────────────────────────────────────────────")
    print("📄 Job Responsibility Extraction – START")
    print(f"▶ DB: {db_name} | Jobs: {jobs_coll_name} | Job-Responsibilities: {job_resp_coll_name} | Tools: {tools_coll_name}")
    print(f"▶ Mode: {'DRY RUN' if args.dry_run else 'WRITE'} | Limit: {args.limit} | Debug: {args.debug}")
    print("────────────────────────────────────────────────")
    
    try:
        db = client[db_name]
        jobs_coll = db[jobs_coll_name]
        job_resp_coll = db[job_resp_coll_name]
        tools_coll = db[tools_coll_name]
        
        jobs_processed = 0
        total_inserted = 0
        
        if args.job_id:
            # Process single job
            jobs_processed, total_inserted = process_single_job(args.job_id, db, jobs_coll, job_resp_coll, tools_coll, args.dry_run, args.debug)
        else:
            # Process recent jobs
            jobs_processed, total_inserted = process_batch_jobs(jobs_coll, job_resp_coll, tools_coll, args.limit, args.dry_run, args.debug)
        
        # Print summary
        print("📊 Summary")
        print("────────────────────────────────────────────────")
        print(f"  Jobs processed: {jobs_processed}")
        print(f"  Responsibilities {'inserted' if not args.dry_run else 'would be inserted'}: {total_inserted}")
        print("✅ Extraction complete.")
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
