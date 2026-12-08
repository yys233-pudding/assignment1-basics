from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from os import PathLike

import regex as re


PAT = re.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
mini_chunk_size=4096


def train_bpe(
    input_path: str | PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    if any(not token for token in special_tokens):
        raise ValueError("Special tokens must be nonempty")
    vocab = {i: bytes([i]) for i in range(256)}
    vocab.update({256 + i: token.encode("utf-8") for i, token in enumerate(special_tokens)})
    assert vocab_size >= len(vocab), "Vocab size must accommodate the initial vocabulary"

    with open(input_path, "rb") as f:
        f.seek(0, 2)
        file_size = f.tell()
        # Small files avoid process startup overhead; large files use four workers.
        chunk_number = 4 if file_size >= 16 * 1024 * 1024 and special_tokens else 1
        boundaries = [0]
        if chunk_number > 1:
            delimiters = sorted(special_tokens, key=len, reverse=True)
            pattern = re.compile(b"|".join(re.escape(token.encode("utf-8")) for token in delimiters))
            overlap = max(len(token.encode("utf-8")) for token in special_tokens) - 1 #用来让相邻两次读取的内容重叠一点，避免特殊 token 恰好被读取边界切成两半。取最长的special_token长度-1
            i = 1
            while i < chunk_number:
                initial_position = i * file_size // chunk_number
                if initial_position > boundaries[-1]:
                    while initial_position < file_size:
                        f.seek(initial_position)
                        data = f.read(max(mini_chunk_size, overlap + 1))
                        match = pattern.search(data)
                        if match:
                            boundaries.append(initial_position + match.start())
                            break
                        if initial_position + len(data) >= file_size:
                            break
                        initial_position += len(data) - overlap #在没有找到 token、也没读到文件末尾时，由这行更新
                i += 1
        boundaries.append(file_size)
    boundaries = sorted(set(boundaries))

    pair_counts = Counter()
    total_counts = Counter()
    if len(boundaries) <= 2:
        sequences = chunk_counter(input_path, 0, file_size, special_tokens, vocab)
        for symbols, count in sequences:
            total_counts[tuple(symbols)] += count
    else:
        with ProcessPoolExecutor(max_workers=chunk_number) as pool:
            futures = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                future = pool.submit(
                    chunk_counter, input_path, start, end, special_tokens, vocab
                )
                futures.append(future)
            for future in futures:
                for symbols, count in future.result():
                    # Counter keys must be hashable, so use a tuple here.
                    total_counts[tuple(symbols)] += count
    sequences = list(total_counts.items())
    pair_to_indices = defaultdict(set)
    for idx, (symbols, count) in enumerate(sequences):
        for pair in pairwise(symbols):
            pair_counts[pair] += count
            pair_to_indices[pair].add(idx)

    merges = []
    while len(vocab) < vocab_size and pair_counts:
        max_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        new_symbol = max_pair[0] + max_pair[1]
        merges.append(max_pair)
        vocab[len(vocab)] = new_symbol

        # Updating the index below can change the set for this pair.
        affected_indices = list(pair_to_indices[max_pair])
        for idx in affected_indices:
            symbols, count = sequences[idx]
            old_pairs = Counter(pairwise(symbols))

            new_symbols = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == max_pair:
                    new_symbols.append(new_symbol)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            sequences[idx] = (new_symbols, count)

            new_pairs = Counter(pairwise(new_symbols))
            for pair, occurrences in old_pairs.items():
                remaining = new_pairs.get(pair, 0)
                pair_counts[pair] += (remaining - occurrences) * count
                if not remaining:
                    pair_to_indices[pair].remove(idx)
                    if not pair_to_indices[pair]:
                        del pair_to_indices[pair]
                        del pair_counts[pair]

            for pair, occurrences in new_pairs.items():
                if pair not in old_pairs:
                    pair_counts[pair] += occurrences * count
                    pair_to_indices[pair].add(idx)

    return vocab, merges

def chunk_counter(input_path:str, initial_position: int,end_position: int, special_tokens: list[str],vocab: dict[int, bytes]) -> list[tuple[list[bytes], int]]:
    
    with open(input_path, "rb") as f:
        f.seek(initial_position)
        data=f.read(end_position-initial_position).decode("utf-8")
    data = data.replace("\r\n", "\n").replace("\r", "\n")
    
    if special_tokens:
        # Match longer tokens first when a special token is a prefix of another.
        delimiters = sorted(special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(token) for token in delimiters)
        chunks = re.split(pattern, data)
        #这里是切分每次处理的文本量
    else:
            chunks = [data]
    # 预分词单词词频统计
    counter = Counter(match.group() for chunk in chunks for match in PAT.finditer(chunk))
    # 对每一种统计过的单词(segment),segment.encode("utf-8")拿到它的utf-8序列整数
    # 再用vocab映射成byte序列记为symbols
    sequences = []
    for segment, count in counter.items():
        symbols = [vocab[value] for value in segment.encode("utf-8")]#用ID找到对应的byte
        sequences.append((symbols, count))
    return sequences
    

