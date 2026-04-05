import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import random

# ---------------------------------------------------
# Task 1: Import Necessary Modules
# ---------------------------------------------------

# ---------------------------------------------------
# Task 2: Load and Preprocess the Text Data
# ---------------------------------------------------
def load_names(filename):
    with open(filename, "r", encoding="utf-8") as f:
        words = [line.strip().lower() for line in f if line.strip()]
    return words

words = load_names("names.txt")
print("Loaded words:", words[:10])

# Build vocabulary
chars = sorted(list(set("".join(words))))
stoi = {ch: i + 1 for i, ch in enumerate(chars)}
stoi["."] = 0  # special end/start token
itos = {i: ch for ch, i in stoi.items()}

vocab_size = len(stoi)
print("Vocabulary:", stoi)
print("Vocabulary size:", vocab_size)

# ---------------------------------------------------
# Task 3: Build and Visualize the Bigram Lookup Table
# ---------------------------------------------------
def build_bigram_table(words, stoi):
    N = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)

    for w in words:
        chs = ["."] + list(w) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            ix1 = stoi[ch1]
            ix2 = stoi[ch2]
            N[ix1, ix2] += 1
    return N

bigram_table = build_bigram_table(words, stoi)
print("\nBigram Lookup Table:")
print(bigram_table)

def visualize_bigram_table(N, itos):
    plt.figure(figsize=(10, 10))
    plt.imshow(N, cmap="Blues")
    plt.title("Bigram Lookup Table")
    plt.xlabel("Next Character")
    plt.ylabel("Current Character")

    for i in range(N.shape[0]):
        for j in range(N.shape[1]):
            chstr = itos[i] + itos[j]
            plt.text(j, i, chstr, ha="center", va="bottom", color="gray", fontsize=8)
            plt.text(j, i, int(N[i, j]), ha="center", va="top", color="black", fontsize=8)

    plt.show()

# Uncomment to visualize
# visualize_bigram_table(bigram_table, itos)

# ---------------------------------------------------
# Task 4: Generate Names with the Bigram Language Model
# ---------------------------------------------------
def generate_name_bigram(N, stoi, itos, max_length=20):
    P = (N + 1).float()
    P = P / P.sum(1, keepdim=True)

    out = []
    ix = 0  # start token "."

    while True:
        p = P[ix]
        ix = torch.multinomial(p, num_samples=1, replacement=True).item()
        if ix == 0 or len(out) >= max_length:
            break
        out.append(itos[ix])

    return "".join(out)

print("\nGenerated names using Bigram Model:")
for _ in range(10):
    print(generate_name_bigram(bigram_table, stoi, itos))

# ---------------------------------------------------
# Task 5: Generate Names Utilizing Trigrams
# ---------------------------------------------------
def build_trigram_table(words, stoi):
    trigram_counts = defaultdict(Counter)

    for w in words:
        chs = [".", "."] + list(w) + ["."]
        for ch1, ch2, ch3 in zip(chs, chs[1:], chs[2:]):
            trigram_counts[(ch1, ch2)][ch3] += 1

    return trigram_counts

trigram_table = build_trigram_table(words, stoi)

def generate_name_trigram(trigram_counts, max_length=20):
    out = []
    ch1, ch2 = ".", "."

    while True:
        next_chars = trigram_counts[(ch1, ch2)]
        if not next_chars:
            break

        chars_list = list(next_chars.keys())
        counts = torch.tensor(list(next_chars.values()), dtype=torch.float)
        probs = counts / counts.sum()

        ch3 = chars_list[torch.multinomial(probs, num_samples=1).item()]
        if ch3 == "." or len(out) >= max_length:
            break

        out.append(ch3)
        ch1, ch2 = ch2, ch3

    return "".join(out)

print("\nGenerated names using Trigram Model:")
for _ in range(10):
    print(generate_name_trigram(trigram_table))

# ---------------------------------------------------
# Task 6: Define a Decoder and Convert Characters to Tensors
# ---------------------------------------------------
def encode_word(word, stoi):
    chars = ["."] + list(word) + ["."]
    return [stoi[ch] for ch in chars]

def decode_indices(indices, itos):
    return "".join(itos[i] for i in indices)

encoded_words = [encode_word(w, stoi) for w in words]

# Prepare training data for RNN
X = []
Y = []

for word in words:
    encoded = encode_word(word, stoi)
    for i in range(len(encoded) - 1):
        X.append(encoded[i])
        Y.append(encoded[i + 1])

X = torch.tensor(X)
Y = torch.tensor(Y)

print("\nSample encoded input-output pairs:")
for i in range(min(10, len(X))):
    print(X[i].item(), "->", Y[i].item())

# ---------------------------------------------------
# Task 7: Design the RNN Architecture for Language Modeling
# ---------------------------------------------------
class CharRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=10, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out)
        return out, hidden

model = CharRNN(vocab_size)
print("\nRNN Model Architecture:")
print(model)

# ---------------------------------------------------
# Task 8: Write Functions to Generate the Text
# ---------------------------------------------------
def generate_name_rnn(model, stoi, itos, max_length=20):
    model.eval()
    result = []
    input_idx = torch.tensor([[stoi["."]]], dtype=torch.long)
    hidden = None

    for _ in range(max_length):
        output, hidden = model(input_idx, hidden)
        probs = torch.softmax(output[0, -1], dim=0)
        next_idx = torch.multinomial(probs, num_samples=1).item()

        if next_idx == stoi["."]:
            break

        result.append(itos[next_idx])
        input_idx = torch.tensor([[next_idx]], dtype=torch.long)

    return "".join(result)

# ---------------------------------------------------
# Task 9: Train the Custom RNN Model
# ---------------------------------------------------
def prepare_sequence_data(words, stoi):
    sequences = []
    targets = []

    for word in words:
        encoded = encode_word(word, stoi)
        for i in range(len(encoded) - 1):
            sequences.append([encoded[i]])
            targets.append(encoded[i + 1])

    return torch.tensor(sequences, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

X_train, Y_train = prepare_sequence_data(words, stoi)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

print("\nTraining RNN model...")

epochs = 200

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    outputs, _ = model(X_train)
    outputs = outputs[:, -1, :]
    loss = criterion(outputs, Y_train)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

print("\nGenerated names using RNN Model:")
for _ in range(10):
    print(generate_name_rnn(model, stoi, itos))