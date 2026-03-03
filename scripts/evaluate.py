import os
import subprocess
import re
import pandas as pd

def parse_all_metrics(output_text):
    """extract the Recall, Precision, F1 of all objects from the Perl script result"""
    sections = {
        "Overall": "Object Identification Performance",
        "Protein": "<protein> Identification Performance",
        "DNA": "<DNA> Identification Performance",
        "RNA": "<RNA> Identification Performance",
        "Cell_Type": "<cell_type> Identification Performance",
        "Cell_Line": "<cell_line> Identification Performance"
    }
    results = {}
    for label, section_header in sections.items():
        if section_header in output_text:
            section_part = output_text.split(section_header)[1]
            pattern = r"FULLY CORRECT answer with class info: \d+ \((\d+\.\d+) / (\d+\.\d+) / (\d+\.\d+)\)"
            match = re.search(pattern, section_part)
            if match:
                results[label] = {"Recall": float(match.group(1)), "Precision": float(match.group(2)), "F1": float(match.group(3))}
    # When Perl exits because ANSWERs: 0 (no entities predicted), it never prints FULLY CORRECT — return Overall 0 so the model still appears in the table
    if not results and "Object Identification Performance" in output_text and "ANSWERs: 0" in output_text:
        results["Overall"] = {"Recall": 0.0, "Precision": 0.0, "F1": 0.0}
    return results

def run_evaluation(dataset_type):
    """evaluate all outputs for a specific dataset (dev or test)"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(root, "outputs")
    gold_file = os.path.join(root, "data", f"{dataset_type}.txt")
    perl_script = os.path.join(root, "data", "evalIOB2.pl")
    dataset_data = []

    # find files starting with the dataset type (e.g. dev_ or test_)
    files = [f for f in os.listdir(output_dir) if f.startswith(f"{dataset_type}_") and f.endswith(".output")]
    files.sort()

    for file_name in files:
        model_name = file_name.replace(f"{dataset_type}_", "").replace(".output", "")
        file_path = os.path.join(output_dir, file_name)
        try:
            cmd = ["perl", perl_script, gold_file, file_path]
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            stdout, _ = process.communicate()
            metrics = parse_all_metrics(stdout)
            for entity_type, scores in metrics.items():
                dataset_data.append({"Model": model_name, "Entity": entity_type, "Precision": scores["Precision"], "Recall": scores["Recall"], "F1-score": scores["F1"]})
        except Exception as e:
            print(f"Error processing {file_name}: {e}")
    return dataset_data

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root, "results")
    os.makedirs(results_dir, exist_ok=True)
    for ds in ["dev", "test"]:
        print(f"\n🚀 evaluating {ds.upper()} dataset...")
        data = run_evaluation(ds)
        if data:
            df = pd.DataFrame(data)
            out_path = os.path.join(results_dir, f"{ds}_evaluation_summary.csv")
            df.to_csv(out_path, index=False)
            print(f"✅ {ds.upper()} results are saved to '{out_path}'.")
            # print the summary on the screen
            print(df[df["Entity"] == "Overall"][["Model", "Precision", "Recall", "F1-score"]].to_string(index=False))
        else:
            print(f"⚠️ {ds.upper()} results file not found or evaluation failed.")

if __name__ == "__main__":
    main()