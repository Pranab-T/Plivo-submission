import torch
import torch.nn as nn
from transformers import AutoModel
from labels import LABEL2ID, ID2LABEL

# Assume the CRF module is implemented or imported here.
# For simplicity in this response, we'll define a placeholder structure.
# In a real competition, you would use a library like 'torchcrf' or a custom implementation.

class BiLSTMCrf(nn.Module):
    """
    Placeholder for the BiLSTM and CRF layers.
    A full implementation would define forward/backward passes 
    including CRF loss calculation and Viterbi decoding.
    """
    def __init__(self, embedding_dim, hidden_dim, num_labels):
        super().__init__()
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            bidirectional=True,
            num_layers=1,
            batch_first=True
        )
        self.hidden2tag = nn.Linear(hidden_dim, num_labels)
        # self.crf = CRF(num_labels, batch_first=True) # Placeholder for CRF layer

        # NOTE: For competition, ensure dropout is set correctly for regularization.
        self.dropout = nn.Dropout(0.3)


    def forward(self, transformer_embeddings, labels=None):
        # 1. Apply dropout
        embeds = self.dropout(transformer_embeddings)

        # 2. Pass embeddings through BiLSTM
        lstm_out, _ = self.lstm(embeds)

        # 3. Project BiLSTM output to tag space
        lstm_feats = self.hidden2tag(lstm_out)

        # 4. CRF layer handles loss calculation (in training) and prediction (inference)
        if labels is not None:
            # In a real CRF implementation, this would compute the negative log likelihood (loss)
            # loss = -self.crf(lstm_feats, labels)
            # return loss, lstm_feats
            
            # Since we're using a placeholder, we use a standard CrossEntropy loss on the features
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(lstm_feats.view(-1, lstm_feats.shape[-1]), labels.view(-1))
            return loss, lstm_feats
        else:
            # In a real CRF implementation, this would run Viterbi decoding for the best path
            # tags = self.crf.decode(lstm_feats)
            # return tags
            
            # Using simple argmax for this placeholder model
            return torch.argmax(lstm_feats, dim=-1)


class TransformerBiLSTMNER(nn.Module):
    def __init__(self, model_name: str, hidden_dim: int = 256):
        super().__init__()
        
        # 1. Load the pre-trained transformer base for embeddings
        self.transformer = AutoModel.from_pretrained(model_name)
        
        # 2. Determine the embedding size from the transformer config
        embedding_dim = self.transformer.config.hidden_size
        num_labels = len(LABEL2ID)
        
        # 3. Add the BiLSTM-CRF head
        self.bilstm_crf_head = BiLSTMCrf(embedding_dim, hidden_dim, num_labels)
        
    def forward(self, input_ids, attention_mask, labels=None):
        # 1. Get transformer outputs (embeddings)
        transformer_output = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        # We use the sequence of hidden states from the last layer (batch_size, seq_len, hidden_size)
        sequence_output = transformer_output.last_hidden_state
        
        # 2. Pass the embeddings to the BiLSTM-CRF head
        loss_or_tags = self.bilstm_crf_head(sequence_output, labels)
        
        # Return results consistent with the training script
        if labels is not None:
            loss, logits = loss_or_tags
            return (loss, logits)
        else:
            tags = loss_or_tags
            return (tags,)


def create_model(model_name: str, bi_lstm_dim: int):
    """
    Main entry point for loading the custom model.
    """
    # Pass the dimension provided by the train script
    return TransformerBiLSTMNER(model_name, bi_lstm_dim)