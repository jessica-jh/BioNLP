import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tag_to_ix, embedding_dim, hidden_dim, 
                 char_vocab_size, char_embedding_dim, char_out_channels, use_cnn=True):
        super(BiLSTM_CRF, self).__init__()
        self.use_cnn = use_cnn
        self.tag_to_ix = tag_to_ix
        self.tagset_size = len(tag_to_ix)

        # 1. Word Embedding
        self.word_embeds = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # 2. Character CNN (optional activation)
        total_input_dim = embedding_dim
        if self.use_cnn:
            self.char_embeds = nn.Embedding(char_vocab_size, char_embedding_dim, padding_idx=0)
            self.char_cnn = nn.Conv1d(in_channels=char_embedding_dim, out_channels=char_out_channels, kernel_size=3, padding=1)
            total_input_dim += char_out_channels

        # 3. Bi-LSTM
        self.lstm = nn.LSTM(total_input_dim, hidden_dim // 2, num_layers=1, bidirectional=True, batch_first=True)
        self.hidden2tag = nn.Linear(hidden_dim, self.tagset_size)

        # 4. Transitions
        self.transitions = nn.Parameter(torch.randn(self.tagset_size, self.tagset_size))
        self.transitions.data[tag_to_ix["<START>"], :] = -10000
        self.transitions.data[:, tag_to_ix["<STOP>"]] = -10000

    def _get_lstm_features(self, sentences, lengths, chars=None):
        embeds = self.word_embeds(sentences)
        
        if self.use_cnn and chars is not None:
            batch_size, seq_len, max_word_len = chars.shape
            chars_reshaped = chars.view(-1, max_word_len)
            char_embeds = self.char_embeds(chars_reshaped).transpose(1, 2)
            char_cnn_out = self.char_cnn(char_embeds)
            char_features, _ = torch.max(char_cnn_out, dim=2)
            char_features = char_features.view(batch_size, seq_len, -1)
            embeds = torch.cat([embeds, char_features], dim=2)

        packed_embeds = pack_padded_sequence(embeds, lengths.cpu(), batch_first=True, enforce_sorted=False)
        lstm_out, _ = self.lstm(packed_embeds)
        lstm_out, _ = pad_packed_sequence(lstm_out, batch_first=True)
        return self.hidden2tag(lstm_out)

    def _forward_alg(self, feats, mask, gold_tags=None, loss_type='log', cost_scale=1.0):
        """Partition function (log-sum-exp). For softmax margin, add Hamming cost to scores."""
        batch_size, seq_len, _ = feats.size()
        init_alphas = torch.full((batch_size, self.tagset_size), -10000.).to(feats.device)
        init_alphas[:, self.tag_to_ix["<START>"]] = 0.
        forward_var = init_alphas

        for t in range(seq_len):
            feat = feats[:, t, :]
            mask_t = mask[:, t].unsqueeze(-1)
            next_tag_var = forward_var.unsqueeze(1) + self.transitions.unsqueeze(0) + feat.unsqueeze(2)
            if loss_type == 'softmax' and gold_tags is not None:
                gold_t = gold_tags[:, t].unsqueeze(1)
                tags_idx = torch.arange(self.tagset_size).to(feats.device).unsqueeze(0)
                cost = (tags_idx != gold_t).float() * cost_scale
                next_tag_var = next_tag_var + cost.unsqueeze(2)
            forward_var = mask_t * torch.logsumexp(next_tag_var, dim=2) + (1 - mask_t) * forward_var

        terminal_var = forward_var + self.transitions[self.tag_to_ix["<STOP>"]].unsqueeze(0)
        return torch.logsumexp(terminal_var, dim=1)

    def _forward_alg_max(self, feats, mask, gold_tags=None, add_cost=False, cost_scale=1.0):
        """Max over paths (Viterbi-style forward). For margin/ramp with Hamming cost."""
        batch_size, seq_len, _ = feats.size()
        init_alphas = torch.full((batch_size, self.tagset_size), -10000.).to(feats.device)
        init_alphas[:, self.tag_to_ix["<START>"]] = 0.
        forward_var = init_alphas

        for t in range(seq_len):
            feat = feats[:, t, :]
            mask_t = mask[:, t].unsqueeze(-1)
            next_tag_var = forward_var.unsqueeze(1) + self.transitions.unsqueeze(0) + feat.unsqueeze(2)
            if add_cost and gold_tags is not None:
                gold_t = gold_tags[:, t].unsqueeze(1)
                tags_idx = torch.arange(self.tagset_size).to(feats.device).unsqueeze(0)
                cost = (tags_idx != gold_t).float() * cost_scale
                next_tag_var = next_tag_var + cost.unsqueeze(2)
            alpha_t, _ = torch.max(next_tag_var, dim=2)
            forward_var = mask_t * alpha_t + (1 - mask_t) * forward_var

        terminal_var = forward_var + self.transitions[self.tag_to_ix["<STOP>"]].unsqueeze(0)
        return torch.max(terminal_var, dim=1)[0]

    def neg_log_likelihood(self, sentences, tags, lengths, mask, chars, loss_type='log', cost_scale=1.0):
        feats = self._get_lstm_features(sentences, lengths, chars)
        gold_score = self._score_sentence(feats, tags, mask)

        if loss_type == 'log':
            forward_score = self._forward_alg(feats, mask, loss_type='log')
            return torch.mean(forward_score - gold_score)

        if loss_type == 'softmax':
            forward_score = self._forward_alg(feats, mask, gold_tags=tags, loss_type='softmax', cost_scale=cost_scale)
            return torch.mean(forward_score - gold_score)

        if loss_type == 'margin':
            forward_max_cost = self._forward_alg_max(feats, mask, gold_tags=tags, add_cost=True, cost_scale=cost_scale)
            return torch.mean(forward_max_cost - gold_score)

        if loss_type == 'ramp':
            forward_max = self._forward_alg_max(feats, mask, add_cost=False)
            forward_max_cost = self._forward_alg_max(feats, mask, gold_tags=tags, add_cost=True, cost_scale=cost_scale)
            return torch.mean(forward_max_cost - forward_max)

        if loss_type == 'soft_ramp':
            forward_log = self._forward_alg(feats, mask, loss_type='log')
            forward_softmax = self._forward_alg(feats, mask, gold_tags=tags, loss_type='softmax', cost_scale=cost_scale)
            return torch.mean(forward_softmax - forward_log)

        raise ValueError(f"Unknown loss_type: {loss_type}")

    def _score_sentence(self, feats, tags, mask):
        batch_size = feats.size(0)
        score = torch.zeros(batch_size).to(feats.device)
        start_tags = torch.full((batch_size, 1), self.tag_to_ix["<START>"], dtype=torch.long).to(feats.device)
        tags_with_start = torch.cat([start_tags, tags], dim=1)
        
        for i in range(feats.size(1)):
            feat = feats[:, i, :]
            mask_t = mask[:, i]
            current_tag = tags_with_start[:, i+1]
            prev_tag = tags_with_start[:, i]
            
            emit_score = torch.gather(feat, 1, current_tag.unsqueeze(1)).squeeze(1)
            trans_score = self.transitions[current_tag, prev_tag]
            score = score + mask_t * (emit_score + trans_score)

        last_tag_idx = mask.sum(1).long()
        last_tags = torch.gather(tags_with_start, 1, last_tag_idx.unsqueeze(1)).squeeze(1)
        score = score + self.transitions[self.tag_to_ix["<STOP>"], last_tags]
        return score

    def forward(self, sentences, lengths, mask, chars):
        lstm_feats = self._get_lstm_features(sentences, lengths, chars)
        return [self._viterbi_decode(lstm_feats[i, :lengths[i].item(), :])[1] for i in range(sentences.shape[0])]

    def _viterbi_decode(self, feats):
        backpointers = []
        forward_var = torch.full((1, self.tagset_size), -10000.).to(feats.device)
        forward_var[0, self.tag_to_ix["<START>"]] = 0

        for feat in feats:
            # PAD (index 0) must not be predicted for real tokens — mask its emission
            feat = feat.clone()
            feat[0] = -10000.0
            bptrs_t = []
            viterbivars_t = []
            for next_tag in range(self.tagset_size):
                next_tag_var = forward_var + self.transitions[next_tag]
                best_tag_id = torch.argmax(next_tag_var, dim=1).item()
                bptrs_t.append(best_tag_id)
                viterbivars_t.append(next_tag_var[0, best_tag_id].view(1))
            forward_var = (torch.cat(viterbivars_t) + feat).view(1, -1)
            backpointers.append(bptrs_t)

        terminal_var = forward_var + self.transitions[self.tag_to_ix["<STOP>"]]
        best_tag_id = torch.argmax(terminal_var, dim=1).item()
        best_path = [best_tag_id]
        for bptrs_t in reversed(backpointers):
            best_tag_id = bptrs_t[best_tag_id]
            best_path.append(best_tag_id)
        best_path.pop(); best_path.reverse()
        return None, best_path