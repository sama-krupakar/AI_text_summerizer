import argparse
import os
from summarizer import Summarizer

def summarize_file(file_path, summarizer, output_dir):
    """Read a text file, summarize it, and save output"""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    summary = summarizer.summarize(text)

    # Save summary to output directory
    file_name = os.path.basename(file_path)
    out_file = os.path.join(output_dir, f"summary_{file_name}")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"✅ Summary saved: {out_file}")

def main():
    parser = argparse.ArgumentParser(description="AI Text Summarizer")
    parser.add_argument("-i", "--input", nargs="+", required=True,
                        help="Path to input file(s) or folder(s)")
    parser.add_argument("-o", "--output", default="summaries",
                        help="Folder to save summaries")

    args = parser.parse_args()
    summarizer = Summarizer()

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Process each input
    for path in args.input:
        if os.path.isfile(path):
            summarize_file(path, summarizer, args.output)
        elif os.path.isdir(path):
            for file in os.listdir(path):
                if file.endswith(".txt"):
                    summarize_file(os.path.join(path, file), summarizer, args.output)
        else:
            print(f"⚠️ Skipping invalid path: {path}")

if __name__ == "__main__":
    main()
