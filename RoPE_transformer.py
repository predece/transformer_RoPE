import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm
import os
import time
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

EMBED_SIZE = 256
MAX_SEQ_LEN = 128

RUN_GENERATION = True
RUN_STUDY = True

DROPOUT = 0.1
EPOCH = 20

CACHE_DIR = r"D:\CACHE_PYTHON"
SAVE_PATH = r"D:\PYTHON_MODEL_SAVE\model_save_transformer_RoPE.pth"

warmup_epochs = 2
total_epochs = EPOCH


################################
os.makedirs(CACHE_DIR, exist_ok=True)

dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", cache_dir=CACHE_DIR)
tokenizer = AutoTokenizer.from_pretrained("gpt2")
device = torch.device("cuda")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

token_id = tokenizer.pad_token_id
vocab_size = tokenizer.vocab_size

def tokenizer_function(examples):
    return tokenizer(examples["text"], truncation=True)

tokenizer_dataset = dataset.map(    
    tokenizer_function,
    batched=True,
    batch_size=100,
    remove_columns=["text"]
)
################################


class Dataset_my:    
    def __init__(self, tokenizer_data):
        self.data = [x for x in tokenizer_data if len(x["input_ids"]) >= 2]
    def __getitem__(self, idx):
        x = self.data[idx]["input_ids"]
        return x
    def __len__(self):
        return len(self.data)

def collate_fn(batch, max_length=128, token_id=token_id):
    pad_token = token_id

    padded_batch = []
    attention_mask = []
    for seq in batch:
        if len(seq) > max_length:
            seq = seq[:max_length]
            attention_mask_ = ([1] * max_length)
        else:
            seq = seq + [pad_token] * (max_length - len(seq))
            attention_mask_ = ([1] * len(seq) + [0] * (max_length - len(seq)))
        padded_batch.append(seq)
        attention_mask.append(attention_mask_)
    return (torch.tensor(padded_batch, dtype=torch.long), torch.tensor(attention_mask, dtype=torch.bool))

class RoPE(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        theta = 1. / base**((torch.arange(0, dim, 2).float())/dim)
        self.register_buffer('theta_cached', theta)
        m = torch.arange(MAX_SEQ_LEN, device=theta.device) #позиции слов в предложении
        freqs = torch.einsum('i,j->ij', m, theta)  #size(255, 16) 
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", torch.cos(emb)[None, None, :, :])
        self.register_buffer("sin_cached", torch.sin(emb)[None, None, :, :])
    def forward(self, x, seq_len = None):
        if seq_len is None:
            seq_len = x.shape[1]
        cos = self.cos_cached[:, :, :seq_len, :].to(x.device)
        sin = self.sin_cached[:, :, :seq_len, :].to(x.device)
        return x * cos + self.rotate_half(x) * sin
    def rotate_half(self, x):
        x1 = x[...,::2]
        x2 = x[...,1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

class RoPEHeadAttention_decoder(nn.Module):
    def __init__(self, embed_size=256, head=8, dropout=DROPOUT):
        super().__init__()
        self.embed_size = embed_size
        self.head_dim = embed_size // head
        self.num_head = head
        self.Q = nn.Linear(embed_size, embed_size)
        self.V = nn.Linear(embed_size, embed_size)
        self.K = nn.Linear(embed_size, embed_size)
        self.rope = RoPE(self.head_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_size)
        self.register_buffer("causal_matrix", torch.triu(torch.ones(MAX_SEQ_LEN, MAX_SEQ_LEN), diagonal=1).bool())
    def forward(self, x, attention_mask):
        batch_size, seq_len, _ = x.shape

        K = self.K(x)
        V = self.V(x)
        Q = self.Q(x)

        causal_matrix = self.causal_matrix[:seq_len, :seq_len]
        attention_mask = attention_mask[:, None, None, :]

        K = K.view(batch_size, seq_len, self.num_head, self.head_dim).transpose(1,2)
        V = V.view(batch_size, seq_len, self.num_head, self.head_dim).transpose(1,2)
        Q = Q.view(batch_size, seq_len, self.num_head, self.head_dim).transpose(1,2)

        K = self.rope(K, seq_len)
        Q = self.rope(Q, seq_len) #4
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim**0.5)
        scores = scores.masked_fill(causal_matrix, -1e9)
        scores = scores.masked_fill(~attention_mask, -1e9)

        normalized = F.softmax(scores, dim=-1)
        dropout = self.dropout(normalized)
        attn_out = torch.matmul(dropout, V)
        attn_out = attn_out.transpose(1,2).contiguous()
        attn_out = attn_out.view(batch_size, seq_len, self.embed_size)

        return attn_out 

class FeedForward(nn.Module):
    def __init__(self, embed_size, ff_milt=4, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_size, embed_size*ff_milt),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_size*ff_milt, embed_size),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout=DROPOUT):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_size)
        self.ln2 = nn.LayerNorm(embed_size)
        self.attn = RoPEHeadAttention_decoder(embed_size=embed_size, head=heads, dropout=dropout)
        self.ff = FeedForward(embed_size=embed_size)
    def forward(self, x, attention_mask):
        x = x + self.attn(self.ln1(x), attention_mask)
        x = x + self.ff(self.ln2(x))
        return x

class TransformerMain(nn.Module):
    def __init__(self, vocab_size, embed_size=256, token_id=token_id, num_layers=6, heads=8):
        super().__init__()
        self.embed_size = embed_size
        self.embed = nn.Embedding(vocab_size, embed_size, padding_idx=token_id)
        self.layers = nn.ModuleList([
            TransformerBlock(embed_size=embed_size, heads=heads) for _ in range(num_layers)
        ])
        self.output_layer = nn.Linear(embed_size, vocab_size)
        self.output_layer.weight = self.embed.weight
        self.ln_final = nn.LayerNorm(embed_size)
    def forward(self, x, attention_mask):
        x = self.embed(x) #3х мерная матрица
        for layer in self.layers:
            x = layer(x, attention_mask)
        x = self.ln_final(x)
        x = self.output_layer(x)
        return x

def causal_loss(model, batch):
    input_ids, attention_mask = batch
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    inputs = input_ids[:, :-1]
    targets = input_ids[:, 1:]
    attention_mask = attention_mask[:, :-1]
    outputs = model(inputs, attention_mask)
    loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))
    return loss

def generate_text(prompt_text, model, max_new_tokens=128, temperature=0.7):
    model.eval()
    input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_output = input_ids[:, -MAX_SEQ_LEN:]
            attention_mask = torch.ones_like(input_output, dtype=torch.bool)
            outputs = model(input_output, attention_mask)
            logits = outputs[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if next_token.item() == tokenizer.eos_token_id:
                break

    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


###################################
model = TransformerMain(vocab_size).to(device=device)   
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
criterion = nn.CrossEntropyLoss(ignore_index=token_id)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCH)
avg_loss = 0
best_val_loss = float('inf')
###################################

# Warmup scheduler
warmup_scheduler = LinearLR(
    optimizer, 
    start_factor=0.00001,  # Начальный LR = 0.01 * base_lr
    end_factor=0.001,     # Конечный LR = 1.0 * base_lr
    total_iters=warmup_epochs
)

# Основной scheduler
cosine_scheduler = CosineAnnealingLR(
    optimizer, 
    T_max=total_epochs - warmup_epochs
)

# Комбинируем
scheduler = SequentialLR(
    optimizer,
    schedulers=[warmup_scheduler, cosine_scheduler],
    milestones=[warmup_epochs]
)

###################################
train_data = Dataset_my(tokenizer_dataset["train"])
loader_data = DataLoader(train_data, shuffle=True, batch_size=32, pin_memory=True, collate_fn=collate_fn)

validation_data = Dataset_my(tokenizer_dataset["validation"])
loader_validation = DataLoader(validation_data, shuffle=True , batch_size=32, pin_memory=True, collate_fn=collate_fn)
###################################


if __name__ == "__main__":
    no_improve = 0
    patience = 5
    if RUN_STUDY:
        print("Начало обучения")
        for ep in range(EPOCH):
            start_time = time.time()
            total_loss = 0
            model.train()

            for i, batch in enumerate(loader_data):
                optimizer.zero_grad()
                loss = causal_loss(model, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()
            avg_loss = total_loss / len(loader_data)
            end_time = time.time()
            print(f"Значения по EPOCH TRAIN - {ep} loss - {avg_loss}. Время затраченное на эпоху (TRAIN) {end_time - start_time:.9f} сек")
            model.eval()
            val_avg_loss = 0
            with torch.no_grad():
                total_loss = 0
                for i, batch in enumerate(loader_validation):
                    loss = causal_loss(model, batch)
                    total_loss += loss.item()
                val_avg_loss = total_loss / len(loader_validation)
                print(f'Значения по EPOCH VALIDATION - {ep} loss - {val_avg_loss}. Время затраченное на эпоху (VALIDATION) {end_time - start_time:.9f} сек')
            if val_avg_loss < best_val_loss:
                best_val_loss = val_avg_loss
                torch.save({'model_state_dict':model.state_dict(), 'EPOCH': ep}, SAVE_PATH)
            else:
                no_improve += 1
            print(f"Время затраченное на эпоху {time.time() - start_time:.9f} сек")
            if no_improve > patience:
                print(f"Модель завершила обучение на {ep} эпохе по причине роста loss \n")
                break
        
    print("Обучение нейросети завершено")
    print("Загрузка модели")

    if RUN_GENERATION:
        print("Загрузка модели")
        checkpoint = torch.load(SAVE_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Модель успешно загружена")

        model.eval()
        prompt = input("Введите предложение: \n")
        generated = generate_text(prompt, model)
        print("\nРезультат:\n", generated)



