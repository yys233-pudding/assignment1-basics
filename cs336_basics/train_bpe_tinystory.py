import cProfile
import pickle
import pstats
from io import StringIO
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil
#查看系统信息的库
from cs336_basics.train_bpe import train_bpe


# This script is intended to live inside cs336_basics/.
ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "data" / "train.txt"
VALID_PATH = ROOT / "data" / "valid.txt"
OUTPUT_DIR = ROOT / "results" / "tinystories"
VOCAB_SIZE = 10_000


def monitor_memory(stop, memory):
    """Sample total RSS for this process and its children every 50 ms."""
    process = psutil.Process()
    #调用 psutil.Process() 只是在获取进程信息，不会启动新进程。
    while True:
        try:
            processes = [process] + process.children(recursive=True)
            #把主进程和它的所有后代进程放进一个列表
        except psutil.Error:
            processes = [process]
        total = 0
        for child in processes:
            try:
                total += child.memory_info().rss
            except psutil.Error:
                # A worker can exit between listing it and reading its RSS.
                continue
        memory["peak_bytes"] = max(memory["peak_bytes"], total)
        if stop.wait(0.05):
            break


def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Training data not found: {INPUT_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    memory = {"peak_bytes": 0}
    stop = Event()
    #创建线程最基本的方式是使用 threading.Thread 类。
    monitor = Thread(target=monitor_memory, args=(stop, memory), daemon=True) 
    #thread_obj = threading.Thread(target=函数名, args=(参数元组,))
    #target: 指定线程启动后要执行的函数。
    #args: 传递给 target 函数的参数，必须是元组类型。如果只有一个参数，需要写成 (参数,) 的形式。
    monitor.start()
    profile = cProfile.Profile()
    #perf_counter() 在训练前后各读一次时钟，相减得到整个训练的实际耗时，包括计算、读文件和等待子进程。
    #cProfile 记录函数调用和耗时，用来找“时间主要花在哪个函数里”。
    start_time = perf_counter()
    try:
        profile.enable()
        vocab, merges = train_bpe(INPUT_PATH, VOCAB_SIZE, ["<|endoftext|>"])
    finally:
        profile.disable()
        end_time = perf_counter()
        stop.set()  # 通知监控线程停止
        monitor.join() # monitor.join() 让主线程等待内存监控线程结束。

    # Pickle preserves bytes, integer IDs, and the order of merges.
    with open(OUTPUT_DIR / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(OUTPUT_DIR / "merges.pkl", "wb") as f:
        pickle.dump(merges, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Inspect learned ordinary tokens, excluding the document separator.
    longest_token = max(
        (token for token in vocab.values() if token != b"<|endoftext|>"),
        key=len,
    )
    summary = (
        f"Training time with profiling: {end_time - start_time:.2f} seconds\n"
        f"Sampled peak total RSS: {memory['peak_bytes'] / 1024**3:.3f} GiB\n"
        f"Vocabulary size: {len(vocab)}\n"
        f"Number of merges: {len(merges)}\n"
        f"Longest ordinary token: {longest_token!r}\n"
        f"Token length: {len(longest_token)} bytes\n"
        f"Token text (invalid UTF-8 replaced): "
        f"{longest_token.decode('utf-8', errors='replace')!r}\n"
    )
    print(summary)
    (OUTPUT_DIR / "summary.txt").write_text(summary, encoding="utf-8")

    profile.dump_stats(str(OUTPUT_DIR / "training.prof"))
    #把完整的性能记录导出到 training.prof，以后可以重新加载分析
    report = StringIO()
    #创建一个内存里的文本缓冲区。你可以把它理解成一张暂时放在内存里的空白纸，接下来把报告写到这里。
    stats = pstats.Stats(profile, stream=report).strip_dirs()
    #pstats.Stats 负责整理 profile 收集到的数据。`stream=report` 让输出写进刚才的缓冲区，`.strip_dirs()` 去掉报告里冗长的目录路径，让函数名更容易看清。
    stats.sort_stats("cumulative").print_stats(25)
    stats.sort_stats("tottime").print_stats(25)
    #往缓冲区里写两份排名，各列前 25 项
    #cumulative	函数自身及其调用的其他函数的总耗时	看哪个流程整体耗时最多
    #tottime	函数自身耗时，排除它调用的其他函数	看哪个函数内部消耗时间最多
    (OUTPUT_DIR / "profile.txt").write_text(report.getvalue(), encoding="utf-8")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
