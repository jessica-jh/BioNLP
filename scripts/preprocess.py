# preprocess.py
from datasets import load_dataset
import os

# TNER bionlp2004 공식 라벨 매핑 딕셔너리
ID_TO_LABEL = {
    0: "O", 
    1: "B-DNA", 
    2: "I-DNA", 
    3: "B-protein", 
    4: "I-protein", 
    5: "B-cell_type", 
    6: "I-cell_type", 
    7: "B-cell_line", 
    8: "I-cell_line", 
    9: "B-RNA", 
    10: "I-RNA"
}

def save_to_bio(dataset_split, output_path, num_sentences=None):
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, example in enumerate(dataset_split):
            if num_sentences is not None and i >= num_sentences:
                break
                
            tokens = example['tokens']
            # 정수 ID를 바로 BIO 문자열 태그로 변환
            tags = [ID_TO_LABEL[tag_id] for tag_id in example['tags']]
            
            for token, tag in zip(tokens, tags):
                f.write(f"{token}\t{tag}\n")
            f.write("\n")

if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root, "data")
    print("Downloading tner/bionlp2004.")
    dataset = load_dataset("tner/bionlp2004")
    
    os.makedirs(data_dir, exist_ok=True)
    
    print("Saving to assignment format...")
    save_to_bio(dataset['train'], os.path.join(data_dir, 'train.txt'))
    save_to_bio(dataset['validation'], os.path.join(data_dir, 'dev.txt'), num_sentences=105)
    save_to_bio(dataset['test'], os.path.join(data_dir, 'test.txt'))
    
    print("Success! 'train.txt', 'dev.txt', 'test.txt' are completely ready in the 'data' folder.")