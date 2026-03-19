def build_vocab(file_path, min_freq=1):
    vocab = {"<PAD>": 0, "<UNK>": 1}
    freq = {}

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            s1, s2, _ = line.strip().split('\t')
            for c in s1 + s2:
                freq[c] = freq.get(c, 0) + 1

    for char, count in freq.items():
        if count >= min_freq:
            vocab[char] = len(vocab)

    return vocab