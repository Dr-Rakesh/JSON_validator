import json
import os
import sys
from typing import Dict, List, Set, Any, Tuple, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
import requests
from azure.identity import DefaultAzureCredential
from concurrent.futures import ThreadPoolExecutor
import re
from urllib.parse import urlparse
import time
import pandas as pd
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("url_validation.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(title="JSON Analysis Tool")

# Azure OpenAI configuration
ENDPOINT = "https://openai-aiattack-msa-001758-swedencentral-adi.openai.azure.com"
DEPLOYMENT = "gpt-5"
API_VERSION = "2023-12-01-preview"

# Key fields to specifically track
KEY_FIELDS_TO_TRACK = ["content", "url", "product", "version"]

class AnalysisResult(BaseModel):
    summary: str
    key_stats: Dict[str, int]
    value_stats: Dict[str, Any]
    detailed_analysis: Dict[str, Any]
    specific_key_stats: Dict[str, Dict[str, int]]
    url_validation: Dict[str, Any]
    pain_points: List[str]
    grey_areas: List[str]
    completeness: int
    conclusion: str

def get_azure_openai_token():
    credential = DefaultAzureCredential()
    token = credential.get_token("https://cognitiveservices.azure.com/.default").token
    return token

def query_openai(prompt: str) -> str:
    """Query Azure OpenAI with the given prompt"""
    token = get_azure_openai_token()
    
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    url = f"{ENDPOINT}/openai/deployments/{DEPLOYMENT}/chat/completions?api-version={API_VERSION}"
    
    body = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant specialized in analyzing JSON data."},
            {"role": "user", "content": prompt}
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, json=body)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        logger.error(f"Error querying OpenAI: {str(e)}")
        if hasattr(response, 'text'):
            logger.error(f"Response: {response.text}")
        return f"Error: {str(e)}"

def check_url(url: str, retries: int = 2, backoff_factor: float = 0.5) -> Dict[str, Any]:
    """Check if a URL is valid and accessible with retry logic"""
    # Basic validation of URL format
    try:
        result = urlparse(url)
        if not all([result.scheme, result.netloc]):
            return {"url": url, "status": "Invalid", "code": None, "error": "Invalid URL format", "domain": None}
        
        domain = result.netloc
        
        # Define different user agents to avoid being blocked
        user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/96.0.4664.110 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/15.0 Safari/605.1.15",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/96.0.4664.110 Safari/537.36",
            "Mozilla/5.0 (iPad; CPU OS 15_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/96.0.4664.36 Mobile/15E148 Safari/604.1"
        ]
        
        # Try with retries and exponential backoff
        for attempt in range(retries + 1):
            try:
                headers = {
                    "User-Agent": user_agents[attempt % len(user_agents)],
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5",
                    "Connection": "keep-alive"
                }
                
                # First try HEAD request (faster)
                response = requests.head(url, headers=headers, timeout=10, allow_redirects=True)
                
                # If HEAD request fails or returns error, try GET request
                if response.status_code >= 400:
                    response = requests.get(url, headers=headers, timeout=15, stream=True)
                    response.close()  # Close the connection without downloading the full content
                
                # Check for various non-standard response codes that might indicate success
                success_codes = [200, 201, 202, 203, 204, 205, 206, 207, 208, 226, 304]
                if response.status_code in success_codes:
                    return {
                        "url": url, 
                        "status": "Pass", 
                        "code": response.status_code, 
                        "error": None,
                        "domain": domain
                    }
                else:
                    error_msg = f"HTTP Status: {response.status_code}"
                    
                    # If this is not the last attempt, retry after a delay
                    if attempt < retries:
                        wait_time = backoff_factor * (2 ** attempt)
                        time.sleep(wait_time)
                        continue
                    
                    return {
                        "url": url, 
                        "status": "Fail", 
                        "code": response.status_code, 
                        "error": error_msg,
                        "domain": domain
                    }
                    
            except requests.RequestException as e:
                error_msg = str(e)
                
                # If this is not the last attempt, retry after a delay
                if attempt < retries:
                    wait_time = backoff_factor * (2 ** attempt)
                    time.sleep(wait_time)
                    continue
                
                return {
                    "url": url, 
                    "status": "Fail", 
                    "code": None, 
                    "error": error_msg,
                    "domain": domain
                }
                
    except Exception as e:
        return {
            "url": url, 
            "status": "Error", 
            "code": None, 
            "error": str(e),
            "domain": result.netloc if 'result' in locals() and hasattr(result, 'netloc') else None
        }

def extract_urls_from_json(data: Any) -> List[Dict[str, Any]]:
    """Extract all URLs from the JSON data with their context"""
    urls = []
    url_regex = re.compile(
        r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+'
        r'(?:/[-\w%!$&\'()*+,;=:@/~]+)*(?:\?[-\w%!$&\'()*+,;=:@/~]*)?(?:#[-\w%!$&\'()*+,;=:@/~]*)?'
    )
    
    def extract_from_value(value, parent_key=None, parent_path=None):
        if isinstance(value, str):
            # If the value is a URL itself
            if url_regex.match(value) and parent_key:
                urls.append({
                    "url": value,
                    "context": parent_key,
                    "path": parent_path,
                    "found_in": "direct_value"
                })
            # Check for URLs within text
            else:
                found_urls = url_regex.findall(value)
                for url in found_urls:
                    urls.append({
                        "url": url,
                        "context": parent_key,
                        "path": parent_path,
                        "found_in": "text_content"
                    })
    
    def traverse_json(obj, path=""):
        if obj is None:
            return
        
        if isinstance(obj, list):
            for i, item in enumerate(obj):
                current_path = f"{path}[{i}]" if path else f"[{i}]"
                
                # Special handling for arrays of URLs
                if path.endswith("url") or path.endswith("urls") or path == "url":
                    if isinstance(item, str) and url_regex.match(item):
                        urls.append({
                            "url": item,
                            "context": "list_item",
                            "path": current_path,
                            "found_in": "direct_value"
                        })
                
                if isinstance(item, (dict, list)):
                    traverse_json(item, current_path)
                else:
                    extract_from_value(item, "list_item", current_path)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                current_path = f"{path}.{key}" if path else key
                
                # Check if the key is 'url' or contains 'url'
                if key == 'url' or 'url' in key.lower() or 'link' in key.lower():
                    if isinstance(value, str) and value:
                        urls.append({
                            "url": value,
                            "context": key,
                            "path": current_path,
                            "found_in": "url_field"
                        })
                    elif isinstance(value, list):
                        # Handle array of URLs
                        for j, url_item in enumerate(value):
                            if isinstance(url_item, str) and url_regex.match(url_item):
                                urls.append({
                                    "url": url_item,
                                    "context": key,
                                    "path": f"{current_path}[{j}]",
                                    "found_in": "url_array"
                                })
                
                # Extract URLs from all string values
                extract_from_value(value, key, current_path)
                
                # Recursively traverse nested objects
                if isinstance(value, (dict, list)):
                    traverse_json(value, current_path)
    
    traverse_json(data)
    
    # Remove duplicates while preserving context
    unique_urls = {}
    for item in urls:
        url = item["url"]
        if url not in unique_urls:
            unique_urls[url] = item
        # If this is a more specific context (like a url field vs text content), prefer it
        elif item["found_in"] in ["url_field", "url_array"] and unique_urls[url]["found_in"] not in ["url_field", "url_array"]:
            unique_urls[url] = item
    
    return list(unique_urls.values())

def validate_urls(urls: List[Dict[str, Any]], max_workers: int = 20, batch_size: int = 50) -> Dict[str, Any]:
    """Validate a list of URLs concurrently with progress display and batching"""
    total_urls = len(urls)
    results = []
    
    logger.info(f"Starting validation of {total_urls} URLs")
    
    # Process URLs in batches to avoid overwhelming the system
    for i in range(0, total_urls, batch_size):
        batch = urls[i:i+batch_size]
        batch_urls = [item["url"] for item in batch]
        
        logger.info(f"Processing batch {i//batch_size + 1}/{(total_urls + batch_size - 1)//batch_size} ({len(batch)} URLs)")
        
        # Use ThreadPoolExecutor for concurrent URL checking with progress bar
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Create a list of futures
            futures = [executor.submit(check_url, url) for url in batch_urls]
            
            # Process results as they complete with a progress bar
            for future in tqdm(futures, desc=f"Batch {i//batch_size + 1}", unit="url"):
                results.append(future.result())
    
    # Count statistics
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "Pass")
    failed = total - passed
    
    # Group results by domain for analysis
    domain_stats = {}
    for result in results:
        domain = result.get("domain")
        if domain:
            if domain not in domain_stats:
                domain_stats[domain] = {"total": 0, "passed": 0, "failed": 0}
            
            domain_stats[domain]["total"] += 1
            if result["status"] == "Pass":
                domain_stats[domain]["passed"] += 1
            else:
                domain_stats[domain]["failed"] += 1
    
    # Sort domains by failure count for easier analysis
    sorted_domains = sorted(
        domain_stats.items(), 
        key=lambda x: (x[1]["failed"], -x[1]["total"]), 
        reverse=True
    )
    
    # Add context information back to results
    for i, result in enumerate(results):
        url = result["url"]
        for item in urls:
            if item["url"] == url:
                results[i]["context"] = item.get("context")
                results[i]["path"] = item.get("path")
                results[i]["found_in"] = item.get("found_in")
                break
    
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_percentage": round((passed / total) * 100) if total > 0 else 0,
        "results": results,
        "domain_stats": sorted_domains
    }

def analyze_json_structure(data: Any) -> Dict[str, Any]:
    """Analyze the structure of the JSON data"""
    # Initialize analysis object
    analysis = {
        "summary": {},
        "key_stats": {},
        "value_stats": {},
        "detailed_analysis": {},
        "specific_key_stats": {},
        "url_validation": {},
        "pain_points": [],
        "grey_areas": [],
        "completeness": 0
    }
    
    # Get basic structure information
    analysis["summary"]["type"] = "Array" if isinstance(data, list) else "Object"
    analysis["summary"]["size"] = len(json.dumps(data))
    analysis["summary"]["top_level_keys"] = len(data) if isinstance(data, list) else len(data.keys())
    
    # Initialize counters and collectors
    all_keys = set()
    all_paths = set()
    key_frequency = {}
    key_value_pairs = {}
    empty_keys = []
    null_values = []
    value_type_count = {
        "string": 0,
        "number": 0,
        "boolean": 0,
        "object": 0,
        "array": 0,
        "null": 0
    }
    nested_objects = []
    arrays = []
    
    # Initialize tracking for specific keys
    specific_key_stats = {key: {"total": 0, "empty": 0, "non_empty": 0} for key in KEY_FIELDS_TO_TRACK}
    
    # Process the JSON structure
    def traverse_json(obj, path=""):
        if obj is None:
            return
        
        if isinstance(obj, list):
            if path:
                arrays.append(path)
            for i, item in enumerate(obj):
                traverse_json(item, f"{path}[{i}]" if path else f"[{i}]")
        elif isinstance(obj, dict):
            if path:
                nested_objects.append(path)
            for key, value in obj.items():
                current_path = f"{path}.{key}" if path else key
                all_keys.add(key)
                all_paths.add(current_path)
                
                # Count key frequency
                key_frequency[key] = key_frequency.get(key, 0) + 1
                
                # Create key-value pair string for counting
                value_str = json.dumps(value)
                key_value_pair = f"{key}:{value_str}"
                key_value_pairs[key_value_pair] = key_value_pairs.get(key_value_pair, 0) + 1
                
                # Check empty and null values
                is_empty = value == "" or (isinstance(value, list) and len(value) == 0) or (
                    isinstance(value, dict) and len(value) == 0)
                
                if is_empty:
                    empty_keys.append(current_path)
                
                if value is None:
                    null_values.append(current_path)
                
                # Track specific keys
                if key in KEY_FIELDS_TO_TRACK:
                    specific_key_stats[key]["total"] += 1
                    if is_empty or value is None:
                        specific_key_stats[key]["empty"] += 1
                    else:
                        specific_key_stats[key]["non_empty"] += 1
                
                # Count value types
                if value is None:
                    value_type_count["null"] += 1
                else:
                    type_name = "array" if isinstance(value, list) else type(value).__name__
                    if type_name == "dict":
                        type_name = "object"
                    elif type_name == "int" or type_name == "float":
                        type_name = "number"
                    if type_name in value_type_count:
                        value_type_count[type_name] += 1
                
                # Recursively traverse nested objects and arrays
                traverse_json(value, current_path)
    
    traverse_json(data)
    
    # Extract and validate URLs
    logger.info("Extracting URLs from JSON data...")
    url_objects = extract_urls_from_json(data)
    logger.info(f"Found {len(url_objects)} unique URLs in the JSON data")
    
    if url_objects:
        logger.info("Starting URL validation...")
        url_validation_results = validate_urls(url_objects)
        logger.info(f"URL validation completed: {url_validation_results['passed']} passed, {url_validation_results['failed']} failed")
    else:
        url_validation_results = {
            "total": 0, 
            "passed": 0, 
            "failed": 0, 
            "pass_percentage": 0, 
            "results": [],
            "domain_stats": []
        }
    
    analysis["url_validation"] = url_validation_results
    
    # Populate the analysis object
    analysis["key_stats"]["unique_keys"] = len(all_keys)
    analysis["key_stats"]["total_paths"] = len(all_paths)
    analysis["key_stats"]["nested_objects"] = len(nested_objects)
    analysis["key_stats"]["arrays"] = len(arrays)
    
    analysis["value_stats"]["empty_values"] = len(empty_keys)
    analysis["value_stats"]["null_values"] = len(null_values)
    analysis["value_stats"]["value_types"] = value_type_count
    
    # Add specific key stats to analysis
    analysis["specific_key_stats"] = specific_key_stats
    
    # Detailed key-value analysis
    repeated_keys = [(k, v) for k, v in key_frequency.items() if v > 1]
    non_repeated_keys = [(k, v) for k, v in key_frequency.items() if v == 1]
    
    key_value_pairs_list = [(k, v) for k, v in key_value_pairs.items()]
    repeated_key_value_pairs = [(k, v) for k, v in key_value_pairs.items() if v > 1]
    non_repeated_key_value_pairs = [(k, v) for k, v in key_value_pairs.items() if v == 1]
    
    analysis["detailed_analysis"]["repeated_keys"] = {
        "count": len(repeated_keys),
        "items": repeated_keys[:10]  # Limit to first 10 for readability
    }
    
    analysis["detailed_analysis"]["non_repeated_keys"] = {
        "count": len(non_repeated_keys),
        "items": non_repeated_keys[:10]  # Limit to first 10 for readability
    }
    
    analysis["detailed_analysis"]["repeated_key_value_pairs"] = {
        "count": len(repeated_key_value_pairs),
        "items": [(pair.split(':', 1)[0], count) for pair, count in repeated_key_value_pairs[:10]]
    }
    
    analysis["detailed_analysis"]["non_repeated_key_value_pairs"] = {
        "count": len(non_repeated_key_value_pairs),
        "items": [(pair.split(':', 1)[0], count) for pair, count in non_repeated_key_value_pairs[:5]]
    }
    
    analysis["detailed_analysis"]["empty_values"] = {
        "count": len(empty_keys),
        "items": empty_keys[:10]
    }
    
    non_empty_paths = [p for p in all_paths if p not in empty_keys and p not in null_values]
    analysis["detailed_analysis"]["non_empty_values"] = {
        "count": len(non_empty_paths),
        "items": non_empty_paths[:10]
    }
    
    # Identify pain points
    if empty_keys:
        analysis["pain_points"].append(f"{len(empty_keys)} fields have empty values, which may indicate missing data.")
    
    if null_values:
        analysis["pain_points"].append(f"{len(null_values)} fields have null values, which may affect data processing.")
    
    if len(repeated_keys) > len(all_keys) * 0.3:
        analysis["pain_points"].append(
            f"High number of repeated keys ({len(repeated_keys)}), which may indicate redundant data structures."
        )
    
    # Add pain points for specific tracked keys
    for key in KEY_FIELDS_TO_TRACK:
        stats = specific_key_stats[key]
        if stats["total"] > 0 and stats["empty"] / stats["total"] > 0.3:
            analysis["pain_points"].append(
                f"Key '{key}' has {stats['empty']} empty values out of {stats['total']} occurrences ({round(stats['empty']*100/stats['total'])}%)."
            )
    
    # Add pain points for URL validation
    if url_validation_results["failed"] > 0:
        analysis["pain_points"].append(
            f"{url_validation_results['failed']} out of {url_validation_results['total']} URLs failed validation ({100-url_validation_results['pass_percentage']}%)."
        )
    
    # Determine completeness and grey areas
    total_fields = len(all_paths)
    missing_fields = len(empty_keys) + len(null_values)
    completeness_percentage = round(((total_fields - missing_fields) / total_fields) * 100) if total_fields > 0 else 100
    analysis["completeness"] = completeness_percentage
    
    if completeness_percentage < 90:
        analysis["grey_areas"].append(
            f"Overall data completeness is only {completeness_percentage}%, with {missing_fields} missing or null values out of {total_fields} total fields."
        )
    
    if value_type_count["null"] > 0:
        analysis["grey_areas"].append(
            f"{value_type_count['null']} null values were found, which may need to be addressed before processing."
        )
    
    # Check for missing critical keys
    for key in KEY_FIELDS_TO_TRACK:
        if specific_key_stats[key]["total"] == 0:
            analysis["grey_areas"].append(f"Key '{key}' was not found in the data, which may be a critical missing field.")
        elif specific_key_stats[key]["empty"] > 0:
            analysis["grey_areas"].append(
                f"Key '{key}' has {specific_key_stats[key]['empty']} empty values that might need attention."
            )
    
    # Grey areas for URL validation
    if url_validation_results["failed"] > url_validation_results["total"] * 0.2:
        analysis["grey_areas"].append(
            f"A significant number of URLs ({url_validation_results['failed']} out of {url_validation_results['total']}) are not accessible, which may impact data usability."
        )
    
    # Generate summary
    summary_text = ""
    if analysis["summary"]["type"] == "Array":
        summary_text = f"The JSON contains an array with {analysis['summary']['top_level_keys']} items. "
    else:
        summary_text = f"The JSON contains an object with {analysis['summary']['top_level_keys']} top-level properties. "
    
    summary_text += f"It has a total of {analysis['key_stats']['unique_keys']} unique keys across {analysis['key_stats']['total_paths']} paths. "
    summary_text += f"The data includes {analysis['key_stats']['nested_objects']} nested objects and {analysis['key_stats']['arrays']} arrays. "
    summary_text += f"The file size is approximately {round(analysis['summary']['size'] / 1024)} KB."
    
    if url_validation_results["total"] > 0:
        summary_text += f" Found {url_validation_results['total']} URLs, of which {url_validation_results['passed']} are valid ({url_validation_results['pass_percentage']}%)."
    
    analysis["summary_text"] = summary_text
    
    # Generate conclusion
    conclusion_text = ""
    if completeness_percentage >= 95:
        conclusion_text = f"The data is very complete ({completeness_percentage}%) with only a few missing values. It's likely ready for processing without significant data quality issues."
    elif completeness_percentage >= 80:
        conclusion_text = f"The data is mostly complete ({completeness_percentage}%), but has some gaps that might need attention depending on your use case."
    else:
        conclusion_text = f"The data has significant completeness issues ({completeness_percentage}%). It may require data cleaning or additional data collection before it can be reliably used."
    
    # Add specific key information to conclusion
    for key in KEY_FIELDS_TO_TRACK:
        stats = specific_key_stats[key]
        if stats["total"] > 0:
            conclusion_text += f"\n\nThe key '{key}' appears {stats['total']} times, with {stats['non_empty']} non-empty values and {stats['empty']} empty values."
    
    # Add URL validation information to conclusion
    if url_validation_results["total"] > 0:
        conclusion_text += f"\n\nURL validation: {url_validation_results['passed']} out of {url_validation_results['total']} URLs are accessible ({url_validation_results['pass_percentage']}%)."
        if url_validation_results["failed"] > 0:
            conclusion_text += f" {url_validation_results['failed']} URLs returned errors or were inaccessible."
            
            # Add domain stats to conclusion
            if url_validation_results.get("domain_stats"):
                conclusion_text += "\n\nDomains with the most failed URLs:"
                for i, (domain, stats) in enumerate(url_validation_results["domain_stats"][:5], 1):
                    if stats["failed"] > 0:
                        conclusion_text += f"\n{i}. {domain}: {stats['failed']} failed out of {stats['total']} ({round(stats['failed']*100/stats['total'])}%)"
    
    analysis["conclusion"] = conclusion_text
    
    return analysis

def analyze_json_with_llm(file_path: str) -> Dict[str, Any]:
    """Analyze a JSON file using both structural analysis and LLM insights"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Structural analysis
        logger.info(f"Starting structural analysis of {file_path}")
        analysis = analyze_json_structure(data)
        logger.info("Structural analysis completed")
        
        # Use LLM for additional insights
        sample_data = json.dumps(data[:2] if isinstance(data, list) else data, indent=2)
        if len(sample_data) > 2000:
            # Truncate for API limits
            sample_data = sample_data[:1000] + "\n...[truncated]...\n" + sample_data[-1000:]
        
        # Prepare LLM prompt
        prompt = f"""Analyze this JSON data and provide insights:
        
{sample_data}

Please provide:
1. Any additional patterns or insights you see in the data structure
2. Suggestions for improving data quality, especially for fields like "content", "url", "product", and "version"
3. Potential use cases for this data
4. Recommendations for handling URL reliability issues, as {analysis['url_validation']['failed']} out of {analysis['url_validation']['total']} URLs were inaccessible
"""
        
        logger.info("Querying OpenAI for additional insights")
        llm_insights = query_openai(prompt)
        logger.info("OpenAI insights received")
        analysis["llm_insights"] = llm_insights
        
        return analysis
    
    except json.JSONDecodeError:
        logger.error("Invalid JSON file")
        raise ValueError("Invalid JSON file")
    except Exception as e:
        logger.error(f"Error analyzing JSON: {str(e)}")
        raise Exception(f"Error analyzing JSON: {str(e)}")

@app.post("/analyze", response_model=Dict[str, Any])
async def analyze_json_file(file_path: str = Form(...)):
    """Analyze a JSON file from the provided file path"""
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    
    try:
        result = analyze_json_with_llm(file_path)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def format_url_results_table(results, show_all=False, sort_by="status"):
    """Format URL validation results into a table for better readability"""
    # Define ASCII color codes
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    RESET = '\033[0m'
    BOLD = '\033[1m'
    
    # Try to get terminal width, default to 100 if can't determine
    try:
        terminal_width = os.get_terminal_size().columns
    except:
        terminal_width = 100
    
    # Calculate column widths based on terminal width
    url_width = min(60, terminal_width - 60)  # Max width for URL column
    context_width = min(20, terminal_width - url_width - 40)  # Width for context column
    
    # Sort results based on the sort_by parameter
    if sort_by == "status":
        # First failed, then errors, then passed
        results = sorted(results, key=lambda x: (0 if x['status'] == "Fail" else (1 if x['status'] == "Error" else 2)))
    elif sort_by == "domain":
        results = sorted(results, key=lambda x: x.get('domain', ''))
    elif sort_by == "context":
        results = sorted(results, key=lambda x: x.get('context', ''))
    
    # Create header
    header = f"{BOLD}{'#':4} {'URL':{url_width}} {'Context':{context_width}} {'Domain':{20}} {'Status':10} {'Code':6} {'Error'}{RESET}"
    separator = "-" * terminal_width
    
    # Create rows
    rows = [header, separator]
    
    # If not showing all, only show failed URLs
    if not show_all:
        results = [r for r in results if r['status'] != "Pass"]
    
    for i, result in enumerate(results, 1):
        url = result['url']
        if len(url) > url_width:
            url = url[:url_width-3] + "..."
        
        context = result.get('context', '')
        if len(context) > context_width:
            context = context[:context_width-3] + "..."
        
        domain = result.get('domain', '')
        if len(domain) > 20:
            domain = domain[:17] + "..."
        
        status_color = GREEN if result['status'] == "Pass" else RED
        status = f"{status_color}{result['status']}{RESET}"
        
        code = str(result['code']) if result['code'] else ""
        error = result['error'] if result['error'] else ""
        if error and len(error) > terminal_width - url_width - context_width - 45:
            error = error[:terminal_width - url_width - context_width - 48] + "..."
        
        row = f"{i:4} {url:{url_width}} {context:{context_width}} {domain:{20}} {status:10} {code:6} {error}"
        rows.append(row)
    
    return "\n".join(rows)

def create_url_report(results, output_path, base_filename):
    """Create comprehensive reports for URL validation results"""
    # Extract results data
    results_data = results.get('results', [])
    if not results_data:
        logger.info("No URL results to report")
        return
    
    # Create DataFrame for easier analysis
    df = pd.DataFrame(results_data)
    
    # Add columns for filtering and reporting
    df['is_valid'] = df['status'] == 'Pass'
    
    # Save all results to CSV
    all_results_csv = f"{output_path}/{base_filename}_all_urls.csv"
    df.to_csv(all_results_csv, index=False)
    logger.info(f"All URL results saved to {all_results_csv}")
    
    # Save failed results to CSV
    failed_df = df[df['status'] != 'Pass']
    if not failed_df.empty:
        failed_results_csv = f"{output_path}/{base_filename}_failed_urls.csv"
        failed_df.to_csv(failed_results_csv, index=False)
        logger.info(f"Failed URL results saved to {failed_results_csv}")
    
    # Create domain-based analysis
    domain_stats = pd.DataFrame(results.get('domain_stats', []), columns=['domain', 'stats'])
    if not domain_stats.empty:
        # Extract nested stats
        domain_stats['total'] = domain_stats['stats'].apply(lambda x: x['total'])
        domain_stats['passed'] = domain_stats['stats'].apply(lambda x: x['passed'])
        domain_stats['failed'] = domain_stats['stats'].apply(lambda x: x['failed'])
        domain_stats['failure_rate'] = domain_stats['failed'] / domain_stats['total']
        domain_stats = domain_stats.drop('stats', axis=1).sort_values('failure_rate', ascending=False)
        
        # Save domain stats to CSV
        domain_stats_csv = f"{output_path}/{base_filename}_domain_stats.csv"
        domain_stats.to_csv(domain_stats_csv, index=False)
        logger.info(f"Domain statistics saved to {domain_stats_csv}")
    
    # Create context-based analysis
    if 'context' in df.columns:
        context_counts = df.groupby(['context', 'status']).size().unstack(fill_value=0)
        if 'Pass' not in context_counts.columns:
            context_counts['Pass'] = 0
        if 'Fail' not in context_counts.columns:
            context_counts['Fail'] = 0
        if 'Error' not in context_counts.columns:
            context_counts['Error'] = 0
            
        context_counts['total'] = context_counts.sum(axis=1)
        context_counts['failure_rate'] = (context_counts['Fail'] + context_counts['Error']) / context_counts['total']
        context_counts = context_counts.sort_values('failure_rate', ascending=False)
        
        # Save context stats to CSV
        context_stats_csv = f"{output_path}/{base_filename}_context_stats.csv"
        context_counts.to_csv(context_stats_csv)
        logger.info(f"Context statistics saved to {context_stats_csv}")
    
    # Create HTML report with interactive tables
    try:
        html_report = f"{output_path}/{base_filename}_url_report.html"
        
        with open(html_report, 'w') as f:
            f.write("""
            <!DOCTYPE html>
            <html>
            <head>
                <title>URL Validation Report</title>
                <style>
                    body { font-family: Arial, sans-serif; margin: 20px; }
                    h1, h2 { color: #333; }
                    table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
                    th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                    th { background-color: #f2f2f2; }
                    .pass { background-color: #dff0d8; }
                    .fail { background-color: #f2dede; }
                    .summary { background-color: #eee; padding: 10px; margin-bottom: 20px; border-radius: 5px; }
                    .filters { margin-bottom: 20px; }
                    .hidden { display: none; }
                </style>
                <script>
                    function filterTable(tableId, statusFilter) {
                        var table = document.getElementById(tableId);
                        var rows = table.getElementsByTagName("tr");
                        
                        for (var i = 1; i < rows.length; i++) {
                            var statusCell = rows[i].getElementsByTagName("td")[4];
                            if (statusCell) {
                                var status = statusCell.textContent || statusCell.innerText;
                                if (statusFilter === "all" || status === statusFilter) {
                                    rows[i].classList.remove("hidden");
                                } else {
                                    rows[i].classList.add("hidden");
                                }
                            }
                        }
                    }
                    
                    function searchTable(tableId, searchText) {
                        var table = document.getElementById(tableId);
                        var rows = table.getElementsByTagName("tr");
                        var searchLower = searchText.toLowerCase();
                        
                        for (var i = 1; i < rows.length; i++) {
                            var found = false;
                            var cells = rows[i].getElementsByTagName("td");
                            
                            for (var j = 0; j < cells.length; j++) {
                                var cellText = cells[j].textContent || cells[j].innerText;
                                if (cellText.toLowerCase().indexOf(searchLower) > -1) {
                                    found = true;
                                    break;
                                }
                            }
                            
                            if (found) {
                                rows[i].classList.remove("hidden");
                            } else {
                                rows[i].classList.add("hidden");
                            }
                        }
                    }
                </script>
            </head>
            <body>
                <h1>URL Validation Report</h1>
            """)
            
            # Write summary section
            f.write(f"""
                <div class="summary">
                    <h2>Summary</h2>
                    <p>Total URLs: {results['total']}</p>
                    <p>Passed: {results['passed']} ({results['pass_percentage']}%)</p>
                    <p>Failed: {results['failed']} ({100 - results['pass_percentage']}%)</p>
                </div>
            """)
            
            # Write domain statistics
            if not domain_stats.empty:
                f.write("""
                    <h2>Domains with Failed URLs</h2>
                    <table>
                        <tr>
                            <th>Domain</th>
                            <th>Total URLs</th>
                            <th>Passed</th>
                            <th>Failed</th>
                            <th>Failure Rate</th>
                        </tr>
                """)
                
                for _, row in domain_stats.iterrows():
                    if row['failed'] > 0:
                        f.write(f"""
                            <tr>
                                <td>{row['domain']}</td>
                                <td>{row['total']}</td>
                                <td>{row['passed']}</td>
                                <td>{row['failed']}</td>
                                <td>{row['failure_rate']:.2%}</td>
                            </tr>
                        """)
                
                f.write("</table>")
            
            # Write context statistics if available
            if 'context' in df.columns:
                f.write("""
                    <h2>URL Context Analysis</h2>
                    <table>
                        <tr>
                            <th>Context</th>
                            <th>Total URLs</th>
                            <th>Passed</th>
                            <th>Failed</th>
                            <th>Error</th>
                            <th>Failure Rate</th>
                        </tr>
                """)
                
                for context, row in context_counts.iterrows():
                    f.write(f"""
                        <tr>
                            <td>{context}</td>
                            <td>{row['total']}</td>
                            <td>{row['Pass']}</td>
                            <td>{row['Fail']}</td>
                            <td>{row['Error']}</td>
                            <td>{row['failure_rate']:.2%}</td>
                        </tr>
                    """)
                
                f.write("</table>")
            
            # Write detailed results table with filtering
            f.write("""
                <h2>URL Validation Details</h2>
                <div class="filters">
                    <label for="statusFilter">Filter by status:</label>
                    <select id="statusFilter" onchange="filterTable('resultsTable', this.value)">
                        <option value="all">All</option>
                        <option value="Pass">Pass</option>
                        <option value="Fail" selected>Fail</option>
                        <option value="Error">Error</option>
                        <option value="Invalid">Invalid</option>
                    </select>
                    
                    <label for="searchInput">Search:</label>
                    <input type="text" id="searchInput" onkeyup="searchTable('resultsTable', this.value)" placeholder="Search...">
                </div>
                
                <table id="resultsTable">
                    <tr>
                        <th>#</th>
                        <th>URL</th>
                        <th>Context</th>
                        <th>Domain</th>
                        <th>Status</th>
                        <th>Code</th>
                        <th>Error</th>
                    </tr>
            """)
            
            # Add all results to the table
            for i, result in enumerate(results_data, 1):
                status_class = "pass" if result['status'] == "Pass" else "fail"
                url = result['url']
                context = result.get('context', '')
                domain = result.get('domain', '')
                status = result['status']
                code = str(result['code']) if result['code'] else ""
                error = result['error'] if result['error'] else ""
                
                # Apply initial filter to show only failures by default
                hidden_class = "hidden" if status == "Pass" else ""
                
                f.write(f"""
                    <tr class="{status_class} {hidden_class}">
                        <td>{i}</td>
                        <td><a href="{url}" target="_blank">{url}</a></td>
                        <td>{context}</td>
                        <td>{domain}</td>
                        <td>{status}</td>
                        <td>{code}</td>
                        <td>{error}</td>
                    </tr>
                """)
            
            f.write("""
                </table>
                
                <script>
                    // Initialize with failures only
                    filterTable('resultsTable', 'Fail');
                </script>
            </body>
            </html>
            """)
        
        logger.info(f"HTML report generated at {html_report}")
        
    except Exception as e:
        logger.error(f"Error creating HTML report: {str(e)}")

# Command line interface
def main():
    if len(sys.argv) != 2:
        print("Usage: python script.py <json_file_path>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        sys.exit(1)
    
    try:
        # Create output directory for reports
        output_dir = os.path.join(os.path.dirname(file_path), "url_reports")
        os.makedirs(output_dir, exist_ok=True)
        
        # Get base filename without extension
        base_filename = os.path.splitext(os.path.basename(file_path))[0]
        
        # Run analysis
        logger.info(f"Starting analysis of {file_path}")
        analysis = analyze_json_with_llm(file_path)
        logger.info("Analysis completed")
        
        # Print results in a structured format
        print("\n===== JSON ANALYSIS RESULTS =====\n")
        
        print("=== DATA SUMMARY ===")
        print(analysis["summary_text"])
        print()
        
        print("=== FIELD ANALYTICS ===")
        print(f"Unique keys: {analysis['key_stats']['unique_keys']}")
        print(f"Total paths: {analysis['key_stats']['total_paths']}")
        print(f"Nested objects: {analysis['key_stats']['nested_objects']}")
        print(f"Arrays: {analysis['key_stats']['arrays']}")
        print(f"Empty values: {analysis['value_stats']['empty_values']}")
        print(f"Null values: {analysis['value_stats']['null_values']}")
        
        print("\nValue types:")
        for type_name, count in analysis['value_stats']['value_types'].items():
            if count > 0:
                print(f"  - {type_name}: {count}")
        
        print("\n=== SPECIFIC KEY STATISTICS ===")
        for key, stats in analysis['specific_key_stats'].items():
            if stats['total'] > 0:
                empty_percent = round((stats['empty'] / stats['total']) * 100) if stats['total'] > 0 else 0
                print(f"Key '{key}':")
                print(f"  - Total occurrences: {stats['total']}")
                print(f"  - Empty values: {stats['empty']} ({empty_percent}%)")
                print(f"  - Non-empty values: {stats['non_empty']} ({100-empty_percent}%)")
            else:
                print(f"Key '{key}': Not found in the data")
        
        print("\n=== URL VALIDATION RESULTS ===")
        url_results = analysis['url_validation']
        print(f"Total URLs found: {url_results['total']}")
        print(f"Working URLs: {url_results['passed']} ({url_results['pass_percentage']}%)")
        print(f"Failed URLs: {url_results['failed']} ({100-url_results['pass_percentage']}%)")
        
        # Create and display domain statistics
        if url_results.get('domain_stats'):
            print("\nDomains with highest failure rates:")
            for i, (domain, stats) in enumerate(url_results['domain_stats'][:10], 1):
                if stats['failed'] > 0:
                    failure_rate = (stats['failed'] / stats['total']) * 100
                    print(f"  {i}. {domain}: {stats['failed']} failed out of {stats['total']} ({round(failure_rate)}%)")
        
        # Display failed URLs
        if url_results['results'] and url_results['failed'] > 0:
            print("\nFailed URLs:")
            print(format_url_results_table(url_results['results'], show_all=False, sort_by="status"))
            
            # Ask if user wants to see all URLs
            show_all = input("\nDo you want to see ALL URLs including successful ones? (y/n): ").lower() == 'y'
            if show_all:
                print("\nAll URLs:")
                print(format_url_results_table(url_results['results'], show_all=True, sort_by="status"))
        
        print("\n=== KEY FREQUENCY ANALYSIS ===")
        print("Repeated keys:", analysis['detailed_analysis']['repeated_keys']['count'])
        if analysis['detailed_analysis']['repeated_keys']['items']:
            for key, count in analysis['detailed_analysis']['repeated_keys']['items'][:5]:
                print(f"  - '{key}': {count} times")
            if len(analysis['detailed_analysis']['repeated_keys']['items']) > 5:
                print("  - ... and more")
        
        print("\nEmpty values:", analysis['detailed_analysis']['empty_values']['count'])
        if analysis['detailed_analysis']['empty_values']['items']:
            for path in analysis['detailed_analysis']['empty_values']['items'][:5]:
                print(f"  - {path}")
            if len(analysis['detailed_analysis']['empty_values']['items']) > 5:
                print("  - ... and more")
        
        print("\n=== ANALYTICS SUMMARY ===")
        print(f"Data completeness: {analysis['completeness']}%")
        
        print("\nPain points:")
        if analysis['pain_points']:
            for point in analysis['pain_points']:
                print(f"  - {point}")
        else:
            print("  - No significant pain points detected")
        
        print("\n=== CONCLUSION ===")
        print(analysis['conclusion'])
        
        print("\nGrey areas:")
        if analysis['grey_areas']:
            for area in analysis['grey_areas']:
                print(f"  - {area}")
        else:
            print("  - No significant grey areas detected")
        
        print("\n=== LLM INSIGHTS ===")
        print(analysis['llm_insights'])
        
        # Create comprehensive URL reports
        if url_results['total'] > 0:
            create_url_report(url_results, output_dir, base_filename)
            print(f"\nDetailed URL validation reports generated in: {output_dir}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        logger.error(f"Error in main execution: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    # If running as script, use CLI
    if len(sys.argv) > 1:
        main()
    # Otherwise, start FastAPI server
    else:
        uvicorn.run(app, host="127.0.0.1", port=8000)