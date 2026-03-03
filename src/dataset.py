import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class NERDataset(Dataset):
    def __init__(self, filepath, word2idx, tag2idx, char2idx):
        self.sentences = []
        self.tags = []
        self.raw_sentences = []
        self.char_sentences = [] # for storing character indices
        
        with open(filepath, 'r', encoding='utf-8') as f:
            words, labels = [], []
            for line in f:
                line = line.strip()
                if not line:
                    if words:
                        self.raw_sentences.append(words)
                        self.sentences.append(torch.tensor([word2idx.get(w, 1) for w in words], dtype=torch.long))
                        self.tags.append(torch.tensor([tag2idx[t] for t in labels], dtype=torch.long))
                        
                        # convert each word to character indices
                        char_ids = []
                        for w in words:
                            char_ids.append(torch.tensor([char2idx.get(c, 1) for c in w], dtype=torch.long))
                        self.char_sentences.append(char_ids)
                        
                        words, labels = [], []
                else:
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        word, tag = parts[0], parts[1]
                        words.append(word)
                        labels.append(tag)
            
            # process the last sentence
            if words:
                self.raw_sentences.append(words)
                self.sentences.append(torch.tensor([word2idx.get(w, 1) for w in words], dtype=torch.long))
                self.tags.append(torch.tensor([tag2idx[t] for t in labels], dtype=torch.long))
                char_ids = []
                for w in words:
                    char_ids.append(torch.tensor([char2idx.get(c, 1) for c in w], dtype=torch.long))
                self.char_sentences.append(char_ids)

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.sentences[idx], self.tags[idx], self.char_sentences[idx]

def collate_fn(batch):
    sentences, tags, char_sentences = zip(*batch)
    lengths = torch.tensor([len(s) for s in sentences], dtype=torch.long)
    
    padded_sentences = pad_sequence(sentences, batch_first=True, padding_value=0)
    padded_tags = pad_sequence(tags, batch_first=True, padding_value=0)
    mask = (padded_sentences != 0).byte()
    
    # Character Padding (pad the longest word length in the batch)
    max_word_len = max([len(c) for sentence in char_sentences for c in sentence])
    batch_size = len(char_sentences)
    max_seq_len = padded_sentences.size(1)
    
    # create 3D tensor: (Batch, MaxSeqLen, MaxWordLen)
    padded_chars = torch.zeros((batch_size, max_seq_len, max_word_len), dtype=torch.long)
    for i, sentence in enumerate(char_sentences):
        for j, word in enumerate(sentence):
            padded_chars[i, j, :len(word)] = word
            
    return padded_sentences, padded_tags, lengths, mask, padded_chars

def build_vocab(train_path):
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    tag2idx = {"<PAD>": 0}
    char2idx = {"<PAD>": 0, "<UNK>": 1}
    
    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    word = parts[0]
                    tag = parts[1]

                    if word not in word2idx: 
                        word2idx[word] = len(word2idx)
                    if tag not in tag2idx: 
                        tag2idx[tag] = len(tag2idx)
                    
                    for char in word:
                        if char not in char2idx: 
                            char2idx[char] = len(char2idx)
                            
    return word2idx, tag2idx, char2idx