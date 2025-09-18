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
        print(f"Error querying OpenAI: {str(e)}")
        if hasattr(response, 'text'):
            print(f"Response: {response.text}")
        return f"Error: {str(e)}"

def analyze_json_structure(data: Any) -> Dict[str, Any]:
    """Analyze the structure of the JSON data"""
    # Initialize analysis object
    analysis = {
        "summary": {},
        "key_stats": {},
        "value_stats": {},
        "detailed_analysis": {},
        "specific_key_stats": {},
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
    
    # Generate summary
    summary_text = ""
    if analysis["summary"]["type"] == "Array":
        summary_text = f"The JSON contains an array with {analysis['summary']['top_level_keys']} items. "
    else:
        summary_text = f"The JSON contains an object with {analysis['summary']['top_level_keys']} top-level properties. "
    
    summary_text += f"It has a total of {analysis['key_stats']['unique_keys']} unique keys across {analysis['key_stats']['total_paths']} paths. "
    summary_text += f"The data includes {analysis['key_stats']['nested_objects']} nested objects and {analysis['key_stats']['arrays']} arrays. "
    summary_text += f"The file size is approximately {round(analysis['summary']['size'] / 1024)} KB."
    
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
    
    analysis["conclusion"] = conclusion_text
    
    return analysis

def analyze_json_with_llm(file_path: str) -> Dict[str, Any]:
    """Analyze a JSON file using both structural analysis and LLM insights"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Structural analysis
        analysis = analyze_json_structure(data)
        
        # Use LLM for additional insights
        sample_data = json.dumps(data, indent=2)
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
"""
        
        llm_insights = query_openai(prompt)
        analysis["llm_insights"] = llm_insights
        
        return analysis
    
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON file")
    except Exception as e:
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
        analysis = analyze_json_with_llm(file_path)
        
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
        
        print("\nRepeated keys:", analysis['detailed_analysis']['repeated_keys']['count'])
        if analysis['detailed_analysis']['repeated_keys']['items']:
            for key, count in analysis['detailed_analysis']['repeated_keys']['items'][:5]:
                print(f"  - '{key}': {count} times")
            if len(analysis['detailed_analysis']['repeated_keys']['items']) > 5:
                print("  - ... and more")
        
        print("\nNon-repeated keys:", analysis['detailed_analysis']['non_repeated_keys']['count'])
        
        print("\nRepeated key-value pairs:", analysis['detailed_analysis']['repeated_key_value_pairs']['count'])
        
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
        
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    # If running as script, use CLI
    if len(sys.argv) > 1:
        main()
    # Otherwise, start FastAPI server
    else:
        uvicorn.run(app, host="127.0.0.1", port=8000)