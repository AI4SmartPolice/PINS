import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

DIM_H_NMR = 28000
DIM_C_NMR = 80
NUM_SUBSTRUCTURES = 957 
DROPOUT_RATE = 0.1
D_MODEL = 512       
MAX_SMILES_LEN = 50 

# --- 1. NMR Encoders ---
class H_NMR_Encoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=64, stride=4, padding=30)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)
        self.drop1 = nn.Dropout1d(DROPOUT_RATE) 
        self.conv2 = nn.Conv1d(32, 64, kernel_size=32, stride=2, padding=15)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)
        self.drop2 = nn.Dropout1d(DROPOUT_RATE) 
        self.conv3 = nn.Conv1d(64, 128, kernel_size=16, stride=2, padding=7)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(2)
        self.drop3 = nn.Dropout1d(DROPOUT_RATE) 
        self.conv4 = nn.Conv1d(128, d_model, kernel_size=8, stride=1, padding=4)
        self.bn4 = nn.BatchNorm1d(d_model)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.drop1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool1(x)
        x = self.drop2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool2(x)
        x = self.drop3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool3(x)
        x = F.relu(self.bn4(self.conv4(x)))
        return x.permute(0, 2, 1)

class C_NMR_Encoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(DIM_C_NMR, d_model),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE), 
            nn.Linear(d_model, d_model)
        )
    def forward(self, x):
        return self.fc(x).unsqueeze(1) 


class ChemT5MultitaskModel(nn.Module):
    def __init__(self, t5_model_name: str, d_model: int):
        super().__init__()
        
        # T5 Backbone
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_model_name)
        self.d_t5 = self.t5.config.d_model 
        self.formula_encoder = self.t5.encoder 
        
        # NMR Branch
        self.h_encoder = H_NMR_Encoder(d_model) 
        self.c_encoder = C_NMR_Encoder(d_model) 
        self.projector = nn.Linear(d_model, self.d_t5)

        self.substruct_head = nn.Sequential(
            nn.Linear(self.d_t5, self.d_t5 // 2),
            nn.ReLU(),
            nn.Dropout(0.1), 
            nn.Linear(self.d_t5 // 2, NUM_SUBSTRUCTURES)
        )
        
    def _encode(self, spectra, f_ids, f_mask):
        # 1. Encode Spectra
        h_feats = self.h_encoder(spectra[:, :28000]) # [B, Seq_H, D]
        c_feats = self.c_encoder(spectra[:, 28000:]) # [B, 1, D]
        
        nmr_proj = self.projector(torch.cat([c_feats, h_feats], dim=1))
        
        # 2. Encode Formula
        f_out = self.formula_encoder(input_ids=f_ids, attention_mask=f_mask)
        f_feats = f_out.last_hidden_state
        
        # 3. Concatenate [Formula, NMR]
        combined = torch.cat([f_feats, nmr_proj], dim=1)
        
        # 4. Global Pooling for Classification
        graph_repr = nmr_proj.mean(dim=1)
        
        return combined, graph_repr

    def forward(self, spectra, f_ids, f_mask, labels=None):
        combined, graph_repr = self._encode(spectra, f_ids, f_mask)

        sub_logits = self.substruct_head(graph_repr)
        
        outputs = self.t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=combined),
            labels=labels
        )
        
        return outputs.loss, sub_logits

    def predict_substructure(self, spectra, f_ids, f_mask):
        self.eval()
        with torch.no_grad():
            _, graph_repr = self._encode(spectra, f_ids, f_mask)
            sub_logits = self.substruct_head(graph_repr)
            return torch.sigmoid(sub_logits)

    def generate(self, spectra, f_ids, f_mask, num_samples, mode='greedy'):
        self.eval()
        with torch.no_grad():
            combined, _ = self._encode(spectra, f_ids, f_mask)
            bs = spectra.size(0)
            
            do_sample = (mode == 'sample') or (num_samples > 1)
            
            gen_ids = self.t5.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=combined),
                max_length=MAX_SMILES_LEN,
                num_beams=1,
                do_sample=do_sample,
                top_k=50 if do_sample else None,
                num_return_sequences=num_samples
            )
            return gen_ids.reshape(bs, num_samples, -1)