import regex as re
from collections.abc import Iterable,Iterator
from itertools import pairwise
import pickle
PAT = re.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

class Tokenizer:
    """A simple tokenizer for encoding and decoding text."""

    def __init__(self, vocab:dict[int, bytes], merges:list[tuple[bytes, bytes]], special_tokens:list[str] | None = None):
        self.vocab = vocab.copy() #浅拷贝用copy(),直接self.vocab=vocab是引用,会修改原本的vocab表
        self.merges = merges.copy()
        self.special_tokens = special_tokens or []
        self.byte_to_id = {
                token_bytes: token_id
                for token_id, token_bytes in self.vocab.items() #反转字典，从字节到 ID 的映射
                }
        self.merge_ranks = {
            pair: rank for rank, pair in enumerate(self.merges)
                    }
        for special_token in self.special_tokens:
            special_token_utf8 = special_token.encode("utf-8")
            if  special_token_utf8 not in self.byte_to_id:
                self.vocab[len(self.byte_to_id)]=special_token_utf8
                self.byte_to_id[special_token_utf8]=len(self.byte_to_id)
        
        
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens:list[str] | None = None):
        with open(vocab_filepath, 'rb') as f:
            vocab=pickle.load(f)
        with open(merges_filepath, 'rb') as f:
            merges=pickle.load(f)
        return cls(vocab, merges, special_tokens) #从文件里加载词表和合并规则，创建一个 Tokenizer 实例的构造函数

    
    def encode(self, text: str) -> list[int]:
        ids = []
        chunks = []
        if self.special_tokens == []:
            chunks = [text]
        else:
            delimiters = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "(" + "|".join(re.escape(token) for token in delimiters) + ")"
            chunks = re.split(pattern, text)

        for chunk in chunks:
            if chunk not in self.special_tokens:
                for match in PAT.finditer(chunk):
                    segment = [bytes([b]) for b in match.group().encode("utf-8")]

                    while len(segment) > 1:
                        best_pair = None
                        best_rank = float("inf")

                        for i in range(len(segment) - 1):
                            pair = (segment[i], segment[i + 1])
                            if pair in self.merge_ranks:
                                rank = self.merge_ranks[pair]
                                if rank < best_rank:
                                    best_rank = rank
                                    best_pair = pair

                        if best_pair is None:
                            break

                        new_segment = []
                        i = 0
                        while i < len(segment):
                            if (i + 1 < len(segment)
                                    and (segment[i], segment[i + 1]) == best_pair):
                                new_segment.append(best_pair[0] + best_pair[1])
                                i += 2
                            else:
                                new_segment.append(segment[i])
                                i += 1

                        segment = new_segment

                    for byte in segment:
                        ids.append(self.byte_to_id[byte])
            else:
                ids.append(self.byte_to_id[chunk.encode("utf-8")])

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            ids = self.encode(text)
            for id in ids:
                yield id
        

    def decode(self, ids: list[int]) -> str:
        segments=[]
        for id in ids:
            segments.append(self.vocab[id])
        return b"".join(segments).decode("utf-8", errors="replace") # 列表要用join拼接成字符串