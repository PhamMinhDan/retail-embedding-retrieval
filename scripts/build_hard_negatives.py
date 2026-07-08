"""
Build hard negative mining pipeline — triplet format tối ưu.

Luồng:
  Dataset_DATN_28k.csv
       ↓ Step 1: Build corpus
       ↓ Step 2: Embed + upsert vào Qdrant
       ↓ Step 3: Load LLM queries từ llm_queries_all_28k.jsonl
                  → chọn 1 query tốt nhất/sản phẩm bằng scoring heuristic
                  → fallback rule query nếu không có trong file LLM
       ↓ Step 4: Retrieve top-K candidates từ Qdrant
       ↓ Step 5: BATCH Judge vòng 1 (LLM_JUDGE_1) — 1 request/query
       ↓ Step 6: BATCH Judge vòng 2 (LLM_JUDGE_2) — 1 request/query
       ↓ Step 7: Ghi training_data.jsonl

Tối ưu so với dùng đầy đủ LLM-generated queries:
  - ~28k queries thay vì ~338k (1 query/sản phẩm thay vì ~12)
  - ~56k request thay vì ~676k
  - ~6 giờ thay vì ~3 ngày
  - MNRL với in-batch negative vẫn đủ training signal
"""

import os, json, time, re, logging, threading
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from tqdm import tqdm

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CORPUS_CSV      = Path("embedding_project/data/Dataset_DATN_28k.csv")
OUT_DIR         = Path("embedding_project/data")
OUT_TRAIN       = OUT_DIR / "train.jsonl"
OUT_VALID       = OUT_DIR / "valid.jsonl"
OUT_TEST        = OUT_DIR / "test.jsonl"
LLM_QUERIES     = Path("embedding_project/data/llm_queries_all_28k.jsonl")

# Split ratios — split theo category_slug group_key
TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

# Qdrant cloud — đã deploy sẵn
# Đặt trong .env:
#   QDRANT_URL=https://qdrant.datn-nextgen-suggest.site
#   QDRANT_API_KEY=<api-key-của-bạn>   (nếu có bật auth, để trống nếu không)
QDRANT_URL      = os.getenv("QDRANT_URL", "http://qdrant.datn-nextgen-suggest.site")
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY", None)
COLLECTION_NAME = "products_corpus"
EMBED_MODEL     = "intfloat/multilingual-e5-base"
EMBED_DIM       = 768
EMBED_BATCH     = 64
EMBED_PREFIX    = "passage: "
QUERY_PREFIX    = "query: "
FORCE_RECREATE  = False              # False = giữ collection hiện tại (đã upsert đúng dữ liệu)

TOP_K           = 20    # candidates retrieve từ Qdrant
MAX_HARD_NEG    = 5     # tối đa hard negative/query (cả 2 LLM đồng ý score ≤ 1)
N_EASY_NEG      = 2     # easy negative bổ sung (score = 0, khác category hoàn toàn)

# 5 API key độc lập → 5 × 40 RPM
NVIDIA_URL      = "https://integrate.api.nvidia.com/v1"
LLM_JUDGE_1     = "meta/llama-4-maverick-17b-128e-instruct"
LLM_JUDGE_2     = "nvidia/llama-3.3-nemotron-super-49b-v1"
RPM_PER_KEY     = 40
EFFECTIVE_RPM   = int(RPM_PER_KEY * 0.8)
MIN_INTERVAL    = 60.0 / EFFECTIVE_RPM
# Batch judge: mỗi query chỉ cần 2 request (1 per LLM) thay vì TOP_K * 2
# → workers tính trong main() dựa trên số keys

# ---------------------------------------------------------------------------
# Query Selector — chọn 1 query tốt nhất từ LLM-generated queries
# ---------------------------------------------------------------------------

def _score_query_quality(query: str, product_name: str) -> float:
    """
    Chấm điểm chất lượng query để chọn query tốt nhất.
    Tiêu chí:
      - Chứa keyword quan trọng từ product_name
      - Không quá ngắn (≥3 từ)
      - Không chứa ký tự đặc biệt lạ
      - Không trùng product_name quá nhiều (tránh overfitting)
    """
    words_q = set(query.lower().split())
    words_p = set(product_name.lower().split())

    # Loại bỏ stopwords khỏi product_name
    stopwords = {"cho", "dành", "phiên", "bản", "hàng", "mới", "hot", "bán", "size", "cỡ",
                 "mua", "bán", "giá", "tốt", "rẻ", "loại", "cái", "sản", "phẩm"}
    words_p_clean = words_p - stopwords

    # Điểm: keyword match
    overlap = len(words_q & words_p_clean)
    match_ratio = overlap / max(len(words_q), 1)

    # Điểm: độ dài hợp lý (3-10 từ)
    length = len(words_q)
    if 3 <= length <= 10:
        length_score = 1.0
    elif length < 3:
        length_score = 0.3
    else:
        length_score = 0.7

    # Trừ điểm nếu query quá giống product_name (overfitting)
    product_match_ratio = overlap / max(len(words_p_clean), 1)
    overfit_penalty = 0.0
    if product_match_ratio > 0.9:
        overfit_penalty = 0.3

    # Trừ điểm nếu có ký tự lạ hoặc query quá generic
    generic_words = {"combo", "giá", "rẻ", "tốt", "mua", "bán", "hàng"}
    if words_q & generic_words:
        generic_score = 0.5
    else:
        generic_score = 1.0

    return match_ratio * 0.4 + length_score * 0.3 + generic_score * 0.3 - overfit_penalty


def load_llm_queries_with_selection(corpus_df: pd.DataFrame) -> List[Dict]:
    """
    Load queries từ llm_queries_all_28k.jsonl, chọn 1 query tốt nhất/sản phẩm.
    Fallback: sinh rule query nếu sản phẩm không có trong file LLM.
    """
    pid_to_name = {str(r["product_id"]): str(r["product_name"]) for _, r in corpus_df.iterrows()}

    # Load tất cả LLM queries
    llm_queries: Dict[str, List[str]] = {}
    with LLM_QUERIES.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                pid = str(item.get("product_id", ""))
                anchors = item.get("anchors", [])
                if pid and anchors:
                    llm_queries[pid] = anchors
            except Exception:
                continue

    log.info("Loaded %d products with LLM queries", len(llm_queries))

    rows = []
    fallback_count = 0
    for _, row in corpus_df.iterrows():
        pid = str(row["product_id"])
        product_name = str(row.get("product_name", ""))

        if pid in llm_queries and llm_queries[pid]:
            # Chọn query tốt nhất
            candidates = llm_queries[pid]
            scored = [
                (q, _score_query_quality(q, product_name))
                for q in candidates
                if q.strip() and len(q.strip()) >= 5
            ]
            if scored:
                scored.sort(key=lambda x: x[1], reverse=True)
                best_query = scored[0][0]
            else:
                best_query = candidates[0]
        else:
            # Fallback: rule query
            best_query = gen_rule_query(row)
            fallback_count += 1

        if best_query:
            rows.append({
                "query": best_query,
                "product_id": pid,
                "query_type": "specific",
            })

    if fallback_count > 0:
        log.warning("Fallback rule query cho %d sản phẩm (không có trong LLM queries)", fallback_count)

    log.info("Selected best query for %d products", len(rows))
    return rows


# ---------------------------------------------------------------------------
# Fallback rule query — dùng khi sản phẩm không có trong llm_queries_all_28k.jsonl
# ---------------------------------------------------------------------------
_MODEL_CODE_RE = re.compile(r"^[a-z]{1,3}\d{2,}[a-z]*$", re.IGNORECASE)


def gen_rule_query(product: Dict) -> str:
    """
    Sinh 1 query đặc trưng nhất từ thông tin sản phẩm.
    Priority: tên rút gọn (bỏ brand, mã model) > category thuần.
    """
    name = str(product.get("product_name", "")).strip()
    cat  = str(product.get("category_name", "")).strip().lower()

    words = name.lower().split()
    filtered = []
    for w in words:
        if _MODEL_CODE_RE.match(w):
            continue
        if w in {"cho", "dành", "phiên", "bản", "hàng", "mới", "hot", "bán", "size", "cỡ"}:
            continue
        filtered.append(w)
    query = " ".join(filtered[:6]).strip()

    if len(query.split()) < 2 and cat:
        query = cat

    return query


# ---------------------------------------------------------------------------
# Multi-key pool — mỗi key độc lập: client + rate limiter riêng
# ---------------------------------------------------------------------------
class _KeySlot:
    """Một khe API key: client riêng + rate limiter riêng."""
    __slots__ = ("client", "lock", "last_call")

    def __init__(self, api_key: str):
        self.client = OpenAI(base_url=NVIDIA_URL, api_key=api_key)
        self.lock = threading.Lock()
        self.last_call = 0.0

    def sleep_to_respect_rate(self):
        with self.lock:
            wait = self.last_call + MIN_INTERVAL - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.time()


def _build_key_slots() -> List["_KeySlot"]:
    """Tự động nhặt NVIDIA_API_KEY_1, _2, _3, ... từ env."""
    keys = []
    for i in range(1, 20):
        k = os.environ.get(f"NVIDIA_API_KEY_{i}")
        if k:
            keys.append(k)
    if not keys:
        raise RuntimeError("Không tìm thấy NVIDIA_API_KEY_n trong env")
    log.info("Sử dụng %d API key NVIDIA", len(keys))
    return [_KeySlot(k) for k in keys]


KEY_SLOTS: List["_KeySlot"] = []       # lazy init trong main()
_dispatch_lock = threading.Lock()
_dispatch_counter = 0


def acquire_slot() -> _KeySlot:
    """Round-robin chọn key slot."""
    global _dispatch_counter
    with _dispatch_lock:
        slot = KEY_SLOTS[_dispatch_counter % len(KEY_SLOTS)]
        _dispatch_counter += 1
    return slot

# ---------------------------------------------------------------------------
# Prompt Judge — BATCH format học từ judge_relevance.txt của thầy
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = """\
Bạn là TRỌNG TÀI đánh giá mức độ liên quan cho hệ thống tìm kiếm thương mại điện tử tiếng Việt.
Cho một CÂU TRUY VẤN và DANH SÁCH sản phẩm ứng viên, hãy chấm điểm 0–3 cho MỖI sản phẩm:

  3 = ĐÚNG thứ người dùng tìm: khớp hoàn toàn ý định query.
  2 = KHỚP / mua thay thế được: cùng loại, thoả thuộc tính quan trọng query nêu.
  1 = CÙNG LOẠI NHƯNG KHÔNG KHỚP: cùng nhóm nhưng SAI thuộc tính/mục đích/đối tượng query yêu cầu.
  0 = KHÔNG LIÊN QUAN: khác loại sản phẩm hoàn toàn.

Nguyên tắc bắt buộc:
- Nếu query nêu thuộc tính cụ thể (màu, kích cỡ, chất liệu, công dụng, đối tượng dùng...)
  mà sản phẩm KHÔNG đáp ứng → cho điểm 1, KHÔNG cho 2.
- Nghiêm khắc: chỉ cho 2 hoặc 3 khi thực sự khớp; phân vân giữa 1 và 2 thì chọn 1.
- Chỉ dựa vào thông tin cho sẵn, KHÔNG suy diễn.
- Chấm ĐỦ tất cả sản phẩm, dùng đúng "id" đã cho.

Trả về DUY NHẤT một JSON (không markdown, không giải thích):
{"labels": [{"id": 1, "score": 0}, {"id": 2, "score": 1}, ...]}"""

JUDGE_USER_TEMPLATE = """\
CÂU TRUY VẤN: "{query}"

DANH SÁCH SẢN PHẨM ỨNG VIÊN:
{candidates_block}

Trả về JSON với đủ {n} nhãn:"""

# ---------------------------------------------------------------------------
# Step 1: Build corpus
# ---------------------------------------------------------------------------
def build_corpus(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["product_id"] = df["product_id"].astype(str)
    df = df.drop_duplicates(subset=["product_id"], keep="first")
    df = df[df["product_name"].astype(str).str.len() > 3]
    for col in ("description", "brand", "category_name"):
        if col in df.columns:
            df[col] = df[col].fillna("")

    def _unescape_double_encoded(text: str) -> str:
        if r"\u" not in text and r"\r" not in text:
            return text
        try:
            return json.loads(f'"{text}"')
        except Exception:
            return text.replace(r"\r", " ").replace(r"\n", " ")

    def _build(row):
        parts = [_unescape_double_encoded(str(row.get("product_name", "")).strip())]
        desc = _unescape_double_encoded(str(row.get("description", "")).strip())
        if desc:
            parts.append(desc[:300])
        cat = str(row.get("category_name", "")).strip()
        if cat:
            parts.append(f"Danh mục: {cat}")
        brand = _unescape_double_encoded(str(row.get("brand", "")).strip())
        if brand and brand.lower() not in ("nan", "no brand", "unknown", "-", ""):
            parts.append(f"Thương hiệu: {brand}")
        price = row.get("price")
        if pd.notna(price):
            try:
                parts.append(f"Giá: {int(float(price)):,} VNĐ")
            except Exception:
                pass
        return " | ".join(p for p in parts if p)

    df["corpus_text"] = df.apply(_build, axis=1)
    log.info("Corpus built: %d sản phẩm", len(df))
    return df

# ---------------------------------------------------------------------------
# Step 2: Embed + upsert vào Qdrant
# ---------------------------------------------------------------------------
def embed_and_upsert(df: pd.DataFrame, model: SentenceTransformer, client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if FORCE_RECREATE and COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        log.info("Qdrant: đã xóa collection cũ (FORCE_RECREATE=True)")
        existing = []
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
    else:
        count = client.count(COLLECTION_NAME).count
        if count == len(df):
            log.info("Qdrant: đã có %d points, bỏ qua upsert", count)
            return
        log.info("Qdrant: %d points ≠ %d sp → re-upsert", count, len(df))

    log.info("Encoding %d texts (batch=%d)...", len(df), EMBED_BATCH)
    texts = [EMBED_PREFIX + t for t in df["corpus_text"].tolist()]
    vectors = model.encode(texts, batch_size=EMBED_BATCH,
                           show_progress_bar=True, normalize_embeddings=True)

    log.info("Upserting...")
    buf = []
    for row_index, (_, row) in enumerate(df.iterrows()):
        pid = str(row["product_id"])
        buf.append(PointStruct(
            id=row_index,
            vector=vectors[row_index].tolist(),
            payload={
                "product_id":    pid,
                "corpus_text":   row["corpus_text"],
                "category_name": (lambda v: None if (pd.isna(v) or str(v).strip() == "") else str(v).strip())(row.get("category_name")),
            },
        ))
        if len(buf) == 256:
            client.upsert(COLLECTION_NAME, points=buf); buf = []
    if buf:
        client.upsert(COLLECTION_NAME, points=buf)
    log.info("Upsert xong %d points", len(df))

# ---------------------------------------------------------------------------
# Step 3: Retrieve candidates
# ---------------------------------------------------------------------------
def retrieve_candidates(
    query: str, pos_pid: str,
    model: SentenceTransformer, client: QdrantClient,
) -> List[Dict]:
    q_vec = model.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    try:
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec,
            limit=TOP_K + 5,
            with_payload=True,
        ).points
    except AttributeError:
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=q_vec,
            limit=TOP_K + 5,
            with_payload=True,
        )
    candidates = []
    for r in results:
        pid = r.payload.get("product_id", "")
        if pid == pos_pid:
            continue
        candidates.append({
            "point_id":     r.id,
            "product_id":   pid,
            "corpus_text":  r.payload.get("corpus_text", ""),
            "category_name": r.payload.get("category_name", ""),
            "embed_score": r.score,
        })
        if len(candidates) >= TOP_K:
            break
    return candidates

# ---------------------------------------------------------------------------
# Step 4 & 5: BATCH Judge — học từ pipeline thầy
# Cải tiến: 1 request chấm toàn bộ TOP_K candidates thay vì TOP_K requests riêng lẻ
# Tiết kiệm: từ ~40 request/query xuống còn 2 request/query (1 per LLM)
# ---------------------------------------------------------------------------
def _build_candidates_block(candidates: List[Dict]) -> str:
    """Build block text liệt kê candidates với id định danh để LLM map kết quả."""
    lines = []
    for i, c in enumerate(candidates, 1):
        text = c["corpus_text"][:200].replace("\n", " ")
        lines.append(f"[id={i}] {text}")
    return "\n".join(lines)


def _parse_judge_response(raw: str, n_candidates: int) -> Dict[int, int]:
    """
    Parse JSON response từ LLM judge.
    Trả về {id: score} cho các id hợp lệ.
    Fallback: nếu JSON lỗi, thử extract từng số trong raw text.
    """
    raw = raw.strip()
    # Thử parse JSON chuẩn
    try:
        m = re.search(r'\{.*"labels".*\}', raw, re.DOTALL)
        if m:
            data = json.loads(m.group())
            return {
                int(item["id"]): int(item["score"])
                for item in data.get("labels", [])
                if 1 <= int(item.get("id", 0)) <= n_candidates
                and item.get("score") in (0, 1, 2, 3)
            }
    except Exception:
        pass
    # Fallback: tìm pattern "id": N, "score": M
    scores = {}
    for m in re.finditer(r'"id"\s*:\s*(\d+).*?"score"\s*:\s*([0-3])', raw, re.DOTALL):
        cid, score = int(m.group(1)), int(m.group(2))
        if 1 <= cid <= n_candidates:
            scores[cid] = score
    return scores


def batch_judge(
    query: str,
    candidates: List[Dict],
    model_name: str,
    slot: _KeySlot,
    max_retries: int = 4,
) -> Dict[int, int]:
    """
    Gửi TOÀN BỘ candidates trong 1 request duy nhất.
    Trả về {candidate_index_1based: score}.
    Nếu thất bại hoàn toàn → trả về {} (không có hard negative nào).
    """
    if not candidates:
        return {}

    candidates_block = _build_candidates_block(candidates)
    user_msg = JUDGE_USER_TEMPLATE.format(
        query=query,
        candidates_block=candidates_block,
        n=len(candidates),
    )

    for attempt in range(max_retries):
        slot.sleep_to_respect_rate()
        try:
            resp = slot.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=0.0,        # deterministic
                max_tokens=700,         # đủ cho ~20 candidates
                timeout=90,
            )
            raw = (resp.choices[0].message.content or "").strip()
            scores = _parse_judge_response(raw, len(candidates))
            if scores:
                return scores
            log.debug("Judge parse empty (attempt %d): %s", attempt + 1, raw[:100])
        except Exception as e:
            wait = (10 + attempt * 10) if "429" in str(e) else (2 + attempt * 2)
            log.debug("Judge %s attempt %d: %s (sleep %ds)",
                      model_name, attempt + 1, str(e)[:80], wait)
            time.sleep(wait)

    log.warning("batch_judge thất bại hoàn toàn cho query: %s", query[:60])
    return {}


def judge_candidates(
    query: str,
    candidates: List[Dict],
    pos_category: Optional[str],
) -> Tuple[List[Dict], List[Dict]]:
    """
    2 vòng BATCH judge:
      Vòng 1: LLM_JUDGE_1 chấm toàn bộ candidates (1 request)
              → giữ score ≤ 1 làm passed_v1
      Vòng 2: LLM_JUDGE_2 chấm lại passed_v1 (1 request)
              → giữ score ≤ 1 → đây là HARD NEGATIVES

    Thêm EASY NEGATIVES: candidates bị cả 2 LLM cho score = 0
    (khác category hoàn toàn, dùng để tăng độ phong phú tập train).

    Trả về (hard_negatives, easy_negatives).
    """
    if not candidates:
        return [], []

    # --- Vòng 1: 1 request duy nhất cho toàn bộ TOP_K candidates ---
    slot_v1 = acquire_slot()
    scores_v1 = batch_judge(query, candidates, LLM_JUDGE_1, slot_v1)
    if not scores_v1:
        return [], []

    passed_v1   = []   # score ≤ 1 → tiềm năng hard negative
    easy_pool   = []   # score = 0 → easy negative

    for i, cand in enumerate(candidates, 1):
        s = scores_v1.get(i)
        if s is None:
            continue
        if s == 0:
            easy_pool.append(cand)
        elif s == 1:
            passed_v1.append(cand)

    # --- Vòng 2: 1 request cho passed_v1 (thường ít hơn nhiều so với TOP_K) ---
    hard_negatives = []
    if passed_v1:
        slot_v2 = acquire_slot()
        scores_v2 = batch_judge(query, passed_v1, LLM_JUDGE_2, slot_v2)
        for i, cand in enumerate(passed_v1, 1):
            s = scores_v2.get(i)
            if s is not None and s <= 1:
                cand["score_llm1"] = scores_v1.get(
                    candidates.index(cand) + 1 if cand in candidates else 0
                )
                cand["score_llm2"] = s
                hard_negatives.append(cand)
            if len(hard_negatives) >= MAX_HARD_NEG:
                break

    # Easy negatives: lấy N_EASY_NEG từ easy_pool, ưu tiên khác category
    if pos_category:
        easy_negatives = [
            c for c in easy_pool
            if c.get("category_name") != pos_category
        ][:N_EASY_NEG]
    else:
        easy_negatives = easy_pool[:N_EASY_NEG]
    # Nếu không đủ easy khác category, lấy thêm từ easy_pool chung
    if len(easy_negatives) < N_EASY_NEG:
        extra = [c for c in easy_pool if c not in easy_negatives]
        easy_negatives += extra[:N_EASY_NEG - len(easy_negatives)]

    return hard_negatives, easy_negatives

# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def _slug_to_split(slug: str, train_ratio: float, valid_ratio: float) -> str:
    """Hash-based deterministic split assignment theo category_slug group."""
    import hashlib
    h = int(hashlib.sha256(slug.encode()).hexdigest(), 16) % 1000
    if h < train_ratio * 1000:
        return "train"
    elif h < (train_ratio + valid_ratio) * 1000:
        return "valid"
    return "test"


def load_done_queries_from_all(out_files: list) -> set:
    """Load (query, product_id) pairs đã xử lý từ tất cả split files."""
    done = set()
    for out_path in out_files:
        if not out_path.exists():
            continue
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    done.add((item.get("query", ""), item.get("product_id", "")))
                except Exception:
                    pass
    return done

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global KEY_SLOTS
    KEY_SLOTS = _build_key_slots()
    n_keys = len(KEY_SLOTS)

    df_corpus = build_corpus(CORPUS_CSV)

    # Build slug → split mapping TRƯỚC build (deterministic, hash-based)
    slug_to_split_map: Dict[str, str] = {}
    for _, row in df_corpus.iterrows():
        slug = str(row["category_slug"]).strip()
        if slug not in slug_to_split_map:
            slug_to_split_map[slug] = _slug_to_split(slug, TRAIN_RATIO, VALID_RATIO)

    n_train = sum(1 for v in slug_to_split_map.values() if v == "train")
    n_valid = sum(1 for v in slug_to_split_map.values() if v == "valid")
    n_test  = sum(1 for v in slug_to_split_map.values() if v == "test")
    log.info("Split groups: train=%d | valid=%d | test=%d (total %d groups)",
             n_train, n_valid, n_test, len(slug_to_split_map))

    # Quick sanity: products per split
    pid_to_split = {str(row["product_id"]): slug_to_split_map.get(str(row["category_slug"]).strip(), "test")
                    for _, row in df_corpus.iterrows()}
    n_p_train = sum(1 for v in pid_to_split.values() if v == "train")
    n_p_valid = sum(1 for v in pid_to_split.values() if v == "valid")
    n_p_test  = sum(1 for v in pid_to_split.values() if v == "test")
    log.info("Split products: train=%d (%.0f%%) | valid=%d (%.0f%%) | test=%d (%.0f%%)",
             n_p_train, n_p_train/len(df_corpus)*100,
             n_p_valid, n_p_valid/len(df_corpus)*100,
             n_p_test,  n_p_test/len(df_corpus)*100)

    pid_to_corpus   = {str(r["product_id"]): r["corpus_text"] for _, r in df_corpus.iterrows()}
    pid_to_category = {
        str(r["product_id"]): (lambda v: None if (pd.isna(v) or str(v).strip() == "") else str(v).strip())(r.get("category_name"))
        for _, r in df_corpus.iterrows()
    }

    log.info("Loading embedding model: %s", EMBED_MODEL)
    embed_model = SentenceTransformer(EMBED_MODEL)
    embed_model.max_seq_length = 512

    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    embed_and_upsert(df_corpus, embed_model, qdrant)

    queries  = load_llm_queries_with_selection(df_corpus)
    done_set = load_done_queries_from_all([OUT_TRAIN, OUT_VALID, OUT_TEST])
    pending  = [q for q in queries if (q["query"], q["product_id"]) not in done_set]
    log.info("Pending: %d queries | đã xong: %d", len(pending), len(done_set))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Mở tất cả file descriptors để append nhanh
    file_map: Dict[str, IO] = {
        "train": OUT_TRAIN.open("a", encoding="utf-8"),
        "valid": OUT_VALID.open("a", encoding="utf-8"),
        "test":  OUT_TEST.open("a", encoding="utf-8"),
    }
    write_lock = threading.Lock()
    success = fail = 0
    t0 = time.time()

    def process_query(item: Dict) -> Optional[Dict]:
        query  = item["query"]
        pid    = item["product_id"]
        qtype  = item["query_type"]
        pos    = pid_to_corpus.get(pid)
        if not pos:
            return None

        # Lấy split từ product_id → deterministic cho mỗi product
        split = pid_to_split.get(pid, "test")

        # Vague: không mine hard negative
        if qtype == "vague":
            return {"query": query, "pos": [pos], "neg": [],
                    "n_hard": 0, "n_easy": 0,
                    "product_id": pid, "query_type": "vague",
                    "split": split}

        # Specific: retrieve → batch judge 2 vòng
        candidates = retrieve_candidates(query, pid, embed_model, qdrant)
        if not candidates:
            return {"query": query, "pos": [pos], "neg": [],
                    "n_hard": 0, "n_easy": 0,
                    "product_id": pid, "query_type": "specific",
                    "split": split}

        pos_category = pid_to_category.get(pid, "")
        hard_negs, easy_negs = judge_candidates(query, candidates, pos_category)

        # neg = hard negatives trước, easy negatives sau
        neg_texts = [c["corpus_text"] for c in hard_negs] + \
                    [c["corpus_text"] for c in easy_negs]

        return {
            "query":      query,
            "pos":        [pos],
            "neg":        neg_texts,
            "n_hard":     len(hard_negs),
            "n_easy":     len(easy_negs),
            "product_id": pid,
            "query_type": "specific",
            "split":      split,
        }

    total_rpm = n_keys * EFFECTIVE_RPM
    n_workers = max(1, total_rpm // 4)

    log.info(
        "Start | %d keys × %d RPM = %d eff | workers=%d | LLM1=%s | LLM2=%s",
        n_keys, RPM_PER_KEY, total_rpm, n_workers, LLM_JUDGE_1, LLM_JUDGE_2,
    )
    log.info(
        "Tiết kiệm RPM: %d request/query (batch) vs %d (cũ) → ~%dx nhanh hơn",
        2, TOP_K * 2, TOP_K,
    )

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(process_query, item): item for item in pending}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Mining"):
            try:
                record = fut.result()
            except Exception as e:
                log.error("Future error: %s", e)
                fail += 1
                continue
            if record is None:
                fail += 1
                continue
            split = record.get("split", "test")
            with write_lock:
                file_map[split].write(json.dumps(record, ensure_ascii=False) + "\n")
            success += 1
            if success % 100 == 0:
                elapsed = time.time() - t0
                log.info("✓ %d/%d | %.1f q/min | fail=%d",
                         success, len(pending),
                         success / max(1, elapsed) * 60, fail)

    elapsed = time.time() - t0
    log.info("DONE. success=%d | fail=%d | %.0f min", success, fail, elapsed / 60)

    # Thống kê từng split
    for split_name, out_path in [("Train", OUT_TRAIN), ("Valid", OUT_VALID), ("Test", OUT_TEST)]:
        if not out_path.exists():
            log.info("Stats %s: no data yet", split_name)
            continue
        from collections import Counter
        with out_path.open() as f:
            recs = [json.loads(l) for l in f if l.strip()]
        nh = Counter(r["n_hard"] for r in recs)
        qt = Counter(r.get("query_type", "specific") for r in recs)
        log.info(
            "Stats [%s]: total=%d | qtype=%s | n_hard=%s | avg_neg=%.2f",
            split_name, len(recs), dict(qt), dict(sorted(nh.items())),
            sum(len(r["neg"]) for r in recs) / max(1, len(recs)),
        )

    # Đóng file descriptors
    for f in file_map.values():
        f.close()

    log.info("All output: train=%s | valid=%s | test=%s",
             OUT_TRAIN, OUT_VALID, OUT_TEST)

if __name__ == "__main__":
    main()