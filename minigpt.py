
import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path(__file__).parent / "dataset"

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "minigpt_checkpoint.pth"

# Training settings
batch_size = 16
block_size = 32

max_iters = 20000
eval_interval = 500

learning_rate = 0.001
eval_iters = 50

# Model settings
n_embd = 64
n_head = 4
n_layer = 2
dropout = 0.1

# Checkpoint settings
RESUME = True
SAVE_INTERVAL = 500

# Text generation settings
GENERATION_LENGTH = 500
TEMPERATURE = 0.8
TOP_K = 10

# Device
device = "cpu"

torch.manual_seed(1337)

print("MiniGPT V4 - Better Text Generation")
print("=" * 50)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading training files...\n")

text_parts = []
loaded_files = []

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATA_PATH}"
    )

for file_path in DATA_PATH.rglob("*.txt"):
    try:
        content = file_path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        if content.strip():
            text_parts.append(content)
            loaded_files.append(file_path)

            print(
                f"Loaded: {file_path.name} "
                f"({len(content):,} characters)"
            )

    except OSError as error:
        print(f"Could not read {file_path}: {error}")

if not text_parts:
    raise ValueError(
        "No usable .txt files found in the dataset folder!"
    )

text = "\n\n".join(text_parts)

print("\nDataset loading complete!")
print(f"Files loaded: {len(loaded_files)}")
print(f"Total characters: {len(text):,}")


# ============================================================
# 3. CHARACTER TOKENIZER
# ============================================================

characters = sorted(list(set(text)))
vocab_size = len(characters)

stoi = {
    character: index
    for index, character in enumerate(characters)
}

itos = {
    index: character
    for index, character in enumerate(characters)
}


def encode(text):
    return [stoi[c] for c in text]


def decode(tokens):
    return "".join([itos[int(i)] for i in tokens])


data = torch.tensor(
    encode(text),
    dtype=torch.long
)

# Train / validation split
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print(f"\nVocabulary size: {vocab_size}")
print(f"Training tokens: {len(train_data):,}")
print(f"Validation tokens: {len(val_data):,}")


# ============================================================
# 4. BATCH GENERATOR
# ============================================================

def get_batch(split):

    source = train_data if split == "train" else val_data

    ix = torch.randint(
        len(source) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


# ============================================================
# 5. SELF ATTENTION HEAD
# ============================================================

class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        key = self.key(x)
        query = self.query(x)

        weights = query @ key.transpose(-2, -1)
        weights = weights * (C ** -0.5)

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        value = self.value(x)

        output = weights @ value

        return output


# ============================================================
# 6. MULTI HEAD ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            num_heads * head_size,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        output = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        output = self.projection(output)

        return self.dropout(output)


# ============================================================
# 7. FEED FORWARD NETWORK
# ============================================================

class FeedForward(nn.Module):

    def __init__(self, n_embd):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 8. TRANSFORMER BLOCK
# ============================================================

class Block(nn.Module):

    def __init__(self, n_embd, n_head):
        super().__init__()

        head_size = n_embd // n_head

        self.attention = MultiHeadAttention(
            n_head,
            head_size
        )

        self.feed_forward = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))

        return x


# ============================================================
# 9. GPT LANGUAGE MODEL
# ============================================================

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head)
            for _ in range(n_layer)
        ])

        self.final_norm = nn.LayerNorm(n_embd)

        self.language_head = nn.Linear(
            n_embd,
            vocab_size
        )

    def forward(self, index, targets=None):

        B, T = index.shape

        token_emb = self.token_embedding(index)

        position = torch.arange(
            T,
            device=device
        )

        position_emb = self.position_embedding(position)

        x = token_emb + position_emb

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.language_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    # ========================================================
    # TEXT GENERATION WITH TEMPERATURE AND TOP-K
    # ========================================================

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None
    ):

        if temperature <= 0:
            raise ValueError("Temperature must be greater than 0.")

        if top_k is not None and top_k < 1:
            raise ValueError("Top-K must be at least 1.")

        for _ in range(max_new_tokens):

            # Keep the latest context
            idx_cond = idx[:, -block_size:]

            # Get predictions
            logits, loss = self(idx_cond)

            # Get predictions for the last character
            logits = logits[:, -1, :]

            # Temperature
            logits = logits / temperature

            # Top-K sampling
            if top_k is not None:

                values, _ = torch.topk(
                    logits,
                    min(top_k, logits.size(-1))
                )

                logits[logits < values[:, [-1]]] = float("-inf")

            # Convert logits into probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Randomly select the next character
            idx_next = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Add new character to context
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ============================================================
# 10. CREATE MODEL AND OPTIMIZER
# ============================================================

model = GPTLanguageModel().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

print(
    f"\nModel parameters: "
    f"{sum(p.numel() for p in model.parameters()):,}"
)


# ============================================================
# 11. SAVE CHECKPOINT
# ============================================================

def save_checkpoint(model, optimizer, iteration):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {

        "iteration": iteration,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "characters": characters,

        "config": {
            "block_size": block_size,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "vocab_size": vocab_size
        },

        "rng_state": torch.get_rng_state()
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH
    )

    print(
        f"\nCheckpoint saved at step {iteration:,}"
    )

    print(f"File: {CHECKPOINT_PATH}")


# ============================================================
# 12. LOAD CHECKPOINT
# ============================================================

def load_checkpoint(model, optimizer):

    if not CHECKPOINT_PATH.exists():

        print("\nNo checkpoint found.")
        print("Starting training from scratch.")

        return 0

    print("\nLoading checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    # Check vocabulary
    if checkpoint["characters"] != characters:

        raise ValueError(
            "Checkpoint vocabulary does not match dataset!"
        )

    # Check model configuration
    current_config = {
        "block_size": block_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "vocab_size": vocab_size
    }

    if checkpoint["config"] != current_config:

        raise ValueError(
            "Checkpoint model configuration does not match!"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    torch.set_rng_state(
        checkpoint["rng_state"]
    )

    start_iteration = checkpoint["iteration"] + 1

    print("\nCheckpoint loaded successfully!")

    print(
        f"Resuming from step: {start_iteration:,}"
    )

    return start_iteration


# ============================================================
# 13. ESTIMATE TRAINING AND VALIDATION LOSS
# ============================================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ============================================================
# 14. TRAINING
# ============================================================

start_iteration = 0

if RESUME:

    start_iteration = load_checkpoint(
        model,
        optimizer
    )

if start_iteration >= max_iters:

    print("\nTraining target already reached!")

    print(
        f"Saved step: {start_iteration:,}"
    )

    print(
        f"Configured max_iters: {max_iters:,}"
    )

    print(
        "Increase max_iters to continue training."
    )

else:

    print("\nStarting training...\n")

    model.train()

    for iteration in range(
        start_iteration,
        max_iters
    ):

        # Evaluate periodically
        if iteration % eval_interval == 0:

            losses = estimate_loss()

            print(
                f"Step {iteration:,}: "
                f"Train loss {losses['train']:.4f}, "
                f"Validation loss {losses['val']:.4f}"
            )

        # Get training batch
        X, Y = get_batch("train")

        # Forward pass
        logits, loss = model(X, Y)

        # Backpropagation
        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        # Update model weights
        optimizer.step()

        # Save checkpoint periodically
        if (iteration + 1) % SAVE_INTERVAL == 0:

            save_checkpoint(
                model,
                optimizer,
                iteration
            )

    # Save final state
    save_checkpoint(
        model,
        optimizer,
        max_iters - 1
    )

    print("\nTraining complete!")


# ============================================================
# 15. GENERATE TEXT
# ============================================================

print("\n--- GENERATED TEXT ---\n")

model.eval()

# ==========================================
# MiniGPT V5 - Interactive Chat
# ==========================================

print("\n" + "=" * 40)
print("       MiniGPT V5 - Chat")
print("=" * 40)

print("\nModel loaded successfully!")
print("Type something and press Enter.")
print("Type 'exit' to quit.\n")

model.eval()

while True:

    prompt = input("You: ").strip()

    # Exit chat
    if prompt.lower() in ["exit", "quit"]:
        print("\nGoodbye!")
        break

    # Don't accept empty prompts
    if not prompt:
        print("Please enter some text.\n")
        continue

    # Keep only characters supported by the tokenizer
    filtered_prompt = "".join(
        char for char in prompt if char in stoi
    )

    # Check whether any characters remain
    if not filtered_prompt:
        print("No supported characters in your prompt.\n")
        continue

    if filtered_prompt != prompt:
        print("Some unsupported characters were removed.")

    # Convert prompt into token IDs
    context = torch.tensor(
        [encode(filtered_prompt)],
        dtype=torch.long,
        device=device
    )

    # Generate text
    with torch.no_grad():
        generated = model.generate(
            context,
            max_new_tokens=GENERATION_LENGTH,
            temperature=TEMPERATURE,
            top_k=TOP_K
        )

    # Decode generated tokens
    output = decode(generated[0].tolist())

    print("\nMiniGPT:", output)
    print("\n" + "-" * 40 + "\n")


print("\n" + "=" * 50)
print("MiniGPT V4 finished!")
