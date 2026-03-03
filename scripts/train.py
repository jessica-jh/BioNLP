import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import time
import os

from src.dataset import build_vocab, NERDataset, collate_fn
from src.model import BiLSTM_CRF

def main():
    parser = argparse.ArgumentParser(description='BiLSTM-CRF NER Training')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--use_cnn', action='store_true', help='Enable Char-CNN')
    parser.add_argument('--loss_type', type=str, default='log',
                        choices=['log', 'softmax', 'margin', 'ramp', 'soft_ramp'],
                        help='Loss: log, softmax (softmax margin), margin (max margin), ramp, soft_ramp')
    parser.add_argument('--cost_scale', type=float, default=1.0, help='Scale factor for Hamming cost in margin/ramp/softmax/soft_ramp')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.01)
    args = parser.parse_args()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Settings: CNN={args.use_cnn}, Loss={args.loss_type}, Batch={args.batch_size}, cost_scale={args.cost_scale}")

    # prepare data
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(root, 'data', 'train.txt')
    dev_path = os.path.join(root, 'data', 'dev.txt')
    test_path = os.path.join(root, 'data', 'test.txt')
    word2idx, tag2idx, char2idx = build_vocab(train_path)
    
    for tag in ["<START>", "<STOP>"]:
        if tag not in tag2idx: tag2idx[tag] = len(tag2idx)
    idx2tag = {v: k for k, v in tag2idx.items()}

    train_loader = DataLoader(NERDataset(train_path, word2idx, tag2idx, char2idx), 
                              batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(NERDataset(dev_path, word2idx, tag2idx, char2idx), 
                            batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(NERDataset(test_path, word2idx, tag2idx, char2idx), 
                             batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # initialize the model
    model = BiLSTM_CRF(len(word2idx), tag2idx, 128, 256, len(char2idx), 30, 50, use_cnn=args.use_cnn).to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # training loop
    for epoch in range(args.epochs):
        start_time = time.time()
        model.train()
        total_loss = 0
        for sentences, tags, lengths, mask, chars in train_loader:
            sentences, tags, mask, chars = [x.to(DEVICE) for x in [sentences, tags, mask, chars]]
            model.zero_grad()
            loss = model.neg_log_likelihood(sentences, tags, lengths, mask, chars, loss_type=args.loss_type, cost_scale=args.cost_scale)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}, Time: {epoch_time:.2f}s")

    # automatically generate the result saving name
    suffix = f"{'cnn' if args.use_cnn else 'base'}_{args.loss_type}"
    out_dir = os.path.join(root, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    
    def save(loader, dataset, name):
        model.eval()
        all_preds = []
        with torch.no_grad():
            for s, t, l, m, c in loader:
                all_preds.extend(model(s.to(DEVICE), l, m.to(DEVICE), c.to(DEVICE)))
        
        with open(name, 'w') as f:
            for i in range(len(dataset)):
                for word, tag_id in zip(dataset.raw_sentences[i], all_preds[i]):
                    tag_str = "O" if tag_id == 0 else idx2tag[tag_id]
                    f.write(f"{word}\t{tag_str}\n")
                f.write("\n")
        print(f"Saved: {name}")

    save(dev_loader, NERDataset(dev_path, word2idx, tag2idx, char2idx), os.path.join(out_dir, f"dev_{suffix}.output"))
    save(test_loader, NERDataset(test_path, word2idx, tag2idx, char2idx), os.path.join(out_dir, f"test_{suffix}.output"))

if __name__ == "__main__":
    main()