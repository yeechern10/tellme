import os

import requests
import random
from tqdm import tqdm
import argparse
import time

from app.db.retrieve import retrieve_leaves_keywords_from_db

def main():
    argument_parser = argparse.ArgumentParser(description="Test Event API")
    argument_parser.add_argument("--num", type=int, default=20, help="Number of keywords to test (default: 20)")
    argument_parser.add_argument("--job", action="store_true",
                                 help="Use the job API (POST /v1/jobs, then poll GET /v1/jobs/{id}) instead of /v1/events:build")
    argument_parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = argument_parser.parse_args()

    keywords_dict = retrieve_leaves_keywords_from_db()

    keywords_list = [keyword.label for keyword in keywords_dict.values()]



    headers = login_headers(args.base_url) if args.job else {}

    for keyword in tqdm(random.sample(keywords_list, k=args.num)):
        print(f"========== Retrieving events for keyword: {keyword} ==========") 
        request_body = {
            "query_list": [keyword],
            "time_range": "pd",
            "language": "en"
            }
        if args.job:
            run_job(args.base_url, request_body, keyword, headers)
            continue
        response = requests.post(f"{args.base_url}/v1/events:build", json=request_body, timeout=900)
        if response.status_code == 200:
            events = response.json()
            if events:
                print(events)
            else:
                print(f"No events found for keyword '{keyword}'")
        else:
            print(f"Failed to retrieve events for keyword '{keyword}'. Status code: {response.status_code}")


def login_headers(base_url: str) -> dict:
    """Submitting a job needs a session: log in as TELLME_USERNAME / TELLME_PASSWORD (env)."""
    username, password = os.environ.get("TELLME_USERNAME"), os.environ.get("TELLME_PASSWORD")
    if not username or not password:
        raise SystemExit("--job needs TELLME_USERNAME and TELLME_PASSWORD set (an account from POST /v1/auth/signup)")
    response = requests.post(f"{base_url}/v1/auth/login", json={"username": username, "password": password},
                             timeout=30)
    if response.status_code != 200:
        raise SystemExit(f"Login failed ({response.status_code}): {response.text}")
    return {"Authorization": f"Bearer {response.json()['token']}"}


def run_job(base_url: str, request_body: dict, keyword: str, headers: dict, poll_seconds: float = 5,
            timeout: float = 1800):
    submitted = requests.post(f"{base_url}/v1/jobs", json=request_body, headers=headers, timeout=30)
    submitted.raise_for_status()
    job_id = submitted.json()["job_id"]
    print(f"Job {job_id} ({'new' if submitted.status_code == 202 else 'already active'})")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = requests.get(f"{base_url}/v1/jobs/{job_id}", timeout=30).json()
        if job["status"] in ("succeeded", "failed"):
            print(job)
            return job
        time.sleep(poll_seconds)
    print(f"Job {job_id} for keyword '{keyword}' still not finished after {timeout:.0f} s")


if __name__ == "__main__":
    main()
