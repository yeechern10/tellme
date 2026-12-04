import sys
from pathlib import Path
import requests
import random
from tqdm import tqdm
import argparse

from app.db.retrieve import retrieve_leaves_keywords_from_db

def main():
    argument_parser = argparse.ArgumentParser(description="Test Event API")
    argument_parser.add_argument("--num", type=int, default=20, help="Number of keywords to test (default: 20)")
    args = argument_parser.parse_args()

    keywords_dict = retrieve_leaves_keywords_from_db()

    keywords_list = [keyword.label for keyword in keywords_dict.values()]



    for keyword in tqdm(random.sample(keywords_list, k=args.num)):
        print(f"========== Retrieving events for keyword: {keyword} ==========") 
        request_body = {
            "query_list": [keyword],
            "time_range": "pd",
            "language": "en"
            }
        url = f"http://localhost:8000/v1/events:build"
        response = requests.post(url, json=request_body)
        if response.status_code == 200:
            events = response.json()
            if events:
                print(events)
            else:
                print(f"No events found for keyword '{keyword}'")
        else:
            print(f"Failed to retrieve events for keyword '{keyword}'. Status code: {response.status_code}") 
            
if __name__ == "__main__":
    main()
