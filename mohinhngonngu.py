

import math
import random
import re
import csv
from collections import defaultdict, Counter


# ==============================
# 1. Đọc và tiền xử lý dữ liệu
# ==============================

def load_corpus(file_path):
    """Đọc corpus từ file CSV (cột đầu tiên) hoặc TXT (mỗi dòng 1 câu)."""
    sentences = []

    if file_path.endswith(".csv"):
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # bỏ header
            for row in reader:
                if row and row[0].strip():
                    sentences.append(row[0].strip())
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    sentences.append(line)

    return sentences


def preprocess(text):
    """Chuyển thường, loại dấu câu thừa, tách âm tiết."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)   # loại tất cả dấu câu
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


# ==============================
# 2. Huấn luyện Bigram Model
# ==============================

def train_bigram_model(sentences):
    """
    Trả về:
      unigram_counts : Counter  – số lần xuất hiện của từng âm tiết
      bigram_counts  : defaultdict(Counter) – bigram_counts[w1][w2] = số lần
      vocab_size     : int
    """
    unigram_counts = Counter()
    bigram_counts  = defaultdict(Counter)

    for sentence in sentences:
        tokens = ["<s>"] + preprocess(sentence) + ["</s>"]

        for i in range(len(tokens) - 1):
            w1, w2 = tokens[i], tokens[i + 1]
            unigram_counts[w1] += 1
            bigram_counts[w1][w2] += 1

        unigram_counts["</s>"] += 1

    vocab_size = len(unigram_counts)
    return unigram_counts, bigram_counts, vocab_size


# ==============================
# 3. Tính xác suất Bigram (Laplace Smoothing)
# ==============================

def get_prob(w1, w2, unigram_counts, bigram_counts, vocab_size):
    """P(w2 | w1) với Laplace smoothing."""
    return (bigram_counts[w1][w2] + 1) / (unigram_counts[w1] + vocab_size)


# ==============================
# 4. Tính xác suất câu
# ==============================

def sentence_probability(sentence_text, unigram_counts, bigram_counts, vocab_size):
    """
    Trả về (log_prob, prob) của câu.
    Dùng log để tránh underflow khi câu dài.
    """
    tokens = ["<s>"] + preprocess(sentence_text) + ["</s>"]
    log_prob = 0.0

    for i in range(len(tokens) - 1):
        w1, w2 = tokens[i], tokens[i + 1]
        p = get_prob(w1, w2, unigram_counts, bigram_counts, vocab_size)
        log_prob += math.log(p)

    return log_prob, math.exp(log_prob)


# ==============================
# 5. Sinh câu từ mô hình
# ==============================

def generate_sentence(unigram_counts, bigram_counts, vocab_size, max_len=25):
    """Sinh câu bằng cách lấy mẫu có trọng số từ bigram."""
    current = "<s>"
    sentence = []

    for _ in range(max_len):
        next_candidates = bigram_counts.get(current)

        if not next_candidates:
            break

        words   = list(next_candidates.keys())
        weights = list(next_candidates.values())
        current = random.choices(words, weights=weights)[0]

        if current == "</s>":
            break

        sentence.append(current)

    return " ".join(sentence)


# ==============================
# 6. Main
# ==============================

def main():
    # --- Đổi đường dẫn phù hợp với máy bạn ---
    file_path = "demo-title.txt"   # hoặc file .txt

    print("=" * 55)
    print("   MÔ HÌNH NGÔN NGỮ BIGRAM – TIẾNG VIỆT (ÂM TIẾT)")
    print("=" * 55)

    # Tải corpus
    sentences = load_corpus(file_path)
    print(f"Tổng số câu    : {len(sentences)}")

    # Huấn luyện
    unigram_counts, bigram_counts, vocab_size = train_bigram_model(sentences)
    print(f"Kích thước từ  : {vocab_size} âm tiết độc lập")
    print(f"Số cặp bigram  : {sum(len(v) for v in bigram_counts.values())}")

    # --------------------------------------------------
    # Tính xác suất một số câu
    # --------------------------------------------------
  
    print("XÁC SUẤT CÂU")
 

    test_sentences = [
        "Hôm nay trời đẹp lắm",
        
    ]

    for s in test_sentences:
        log_p, p = sentence_probability(s, unigram_counts, bigram_counts, vocab_size)
        print(f"Câu   : {s}")
        print(f"Log P = {log_p:.4f}  |  P = {p:.4e}")
        print()

    # --------------------------------------------------
    # Sinh câu
    # --------------------------------------------------

    print("CÂU SINH RA TỪ MÔ HÌNH")
    

    for i in range(10):
        print(f"Câu {i+1:2d}: {generate_sentence(unigram_counts, bigram_counts, vocab_size)}")


if __name__ == "__main__":
    main()