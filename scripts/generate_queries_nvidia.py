"""
Generate natural search queries for Vietnamese e-commerce products using NVIDIA NIM
(meta/llama-4-maverick-17b-128e-instruct) via OpenAI-compatible endpoint.

Output format (JSONL):
  {
    "product_id": "1",
    "anchors":       ["query cụ thể có dấu", ..., "query khong dau"],
    "vague_anchors": ["từ chung tự nhiên", ...]   ← LLM sinh, không phải category_name database
  }

Thay đổi so với v2:
- vague_anchors nay do LLM sinh (tự nhiên, đa dạng) thay vì lấy thẳng category_name.
  LLM nhận category_name làm gợi ý nhưng phải diễn đạt lại theo cách người dùng thật gõ.
- build_category_anchors() giữ lại làm fallback khi LLM không sinh được vague_anchors.
- process_parsed() đọc thêm field "vague" từ LLM output.
- Prompt cập nhật: thêm section VAGUE ANCHORS với ví dụ sai/đúng.
"""

import os, json, time, re, logging, threading
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
INVOKE_URL          = "https://integrate.api.nvidia.com/v1"
MODEL_NAME          = "meta/llama-4-maverick-17b-128e-instruct"
BATCH_SIZE          = 5
QUERIES_PER_PRODUCT = 10
VAGUE_PER_PRODUCT   = 3    # số vague_anchors LLM sinh cho mỗi sản phẩm
MIN_VALID_PER_PRODUCT = 7  # tối thiểu query có dấu/sp trước khi regen
MAX_REGEN_ROUNDS    = 3

# Rate limit (per key) — mỗi key chạy độc lập
RPM_LIMIT_PER_KEY = 40
EFFECTIVE_RPM_PER_KEY = int(RPM_LIMIT_PER_KEY * 0.8)
MIN_INTERVAL_PER_KEY = 60.0 / EFFECTIVE_RPM_PER_KEY
BATCH_WORKERS_PER_KEY = max(1, EFFECTIVE_RPM_PER_KEY // 16)

CORPUS_PATH = Path("embedding_project/data/Dataset_DATN_28k.csv")
OUT_PATH    = Path("embedding_project/data/llm_queries_all_28k.jsonl")

# ---------------------------------------------------------------------------
# Multi-key client pool
# ---------------------------------------------------------------------------
class _KeySlot:
    """Một khe API key: client riêng + rate limiter riêng."""
    __slots__ = ("client", "lock", "last_call")

    def __init__(self, api_key: str):
        self.client = OpenAI(base_url=INVOKE_URL, api_key=api_key)
        self.lock = threading.Lock()
        self.last_call = 0.0

    def sleep_to_respect_rate(self):
        with self.lock:
            wait = self.last_call + MIN_INTERVAL_PER_KEY - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.time()


def _build_key_slots() -> List[_KeySlot]:
    """Tự động nhặt NVIDIA_API_KEY_1, _2, _3, ... từ env."""
    keys = []
    for i in range(1, 10):
        k = os.environ.get(f"NVIDIA_API_KEY_{i}")
        if k:
            keys.append(k)
    if not keys:
        raise RuntimeError("Không tìm thấy NVIDIA_API_KEY_n trong env")
    log.info("Sử dụng %d API key NVIDIA", len(keys))
    return [_KeySlot(k) for k in keys]


KEY_SLOTS: List[_KeySlot] = []        # lazy init trong main() để log chính xác
_dispatch_lock = threading.Lock()
_dispatch_counter = 0


def acquire_slot() -> _KeySlot:
    """Round-robin chọn key slot; block nhẹ nếu key đang busy (rate limited)."""
    global _dispatch_counter
    with _dispatch_lock:
        slot = KEY_SLOTS[_dispatch_counter % len(KEY_SLOTS)]
        _dispatch_counter += 1
    return slot

# ---------------------------------------------------------------------------
# Prompt — sinh cả specific query + vague_anchors từ LLM
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """\
Bạn là chuyên gia phân tích hành vi tìm kiếm của người dùng trên sàn thương mại điện tử Việt Nam.

Nhiệm vụ: Với MỖI sản phẩm dưới đây, sinh ra:
  (A) CHÍNH XÁC {n} câu truy vấn CỤ THỂ (specific queries)
  (B) CHÍNH XÁC {v} câu truy vấn CHUNG CHUNG (vague_anchors)

══════════════════════════════════════════════
PHẦN A — {n} SPECIFIC QUERIES (mỗi sản phẩm)
══════════════════════════════════════════════
Giống như người Việt thật gõ vào ô tìm kiếm khi muốn mua đúng sản phẩm này.

YÊU CẦU:
1. PHẢI viết có dấu tiếng Việt đầy đủ. TUYỆT ĐỐI không viết không dấu.
   ✗ SAI: "ghe van phong co tua dau"   ✓ ĐÚNG: "ghế văn phòng có tựa đầu"
   ✗ SAI: "dong ho chong nuoc"          ✓ ĐÚNG: "đồng hồ chống nước"
   ✗ SAI: "quan ao the thao nu"         ✓ ĐÚNG: "quần áo thể thao nữ"
2. KHÔNG chứa tên sản phẩm chính xác, mã model, hoặc tên thương hiệu.
3. Độ dài: 2–10 từ, tự nhiên, ngắn gọn.
4. Đa dạng intent (mỗi query 1 intent):
   use_case / feature / audience / price / occasion / problem / conversational / comparison / vague / specific_detail

══════════════════════════════════════════════
PHẦN B — {v} VAGUE ANCHORS (mỗi sản phẩm)
══════════════════════════════════════════════
Là từ/cụm ngắn CHỈ DANH MỤC CHA hoặc NHU CẦU CHUNG — người dùng gõ khi chưa biết
rõ muốn mua gì, nhưng kết quả vẫn nên hiển thị sản phẩm này.

YÊU CẦU:
1. PHẢI có dấu tiếng Việt đầy đủ.
2. KHÔNG dùng nguyên tên category từ database — diễn đạt lại tự nhiên như người thật gõ.
   ✗ SAI (copy database): "Cây cảnh & Lọ hoa"   ✓ ĐÚNG: "đồ trang trí nhà"
   ✗ SAI (copy database): "Bún - Phở - Miến"     ✓ ĐÚNG: "món nước ăn sáng"
   ✗ SAI (copy database): "Đồng hồ đeo tay Nam"  ✓ ĐÚNG: "đồng hồ nam"
3. Ngắn: 1–5 từ. Khác nhau về góc nhìn (danh mục / nhu cầu / ngữ cảnh dùng).
4. Mỗi vague anchor phải có thể map với NHIỀU sản phẩm cùng nhóm, không chỉ 1 sản phẩm.
   Ví dụ tốt cho nhóm "ghế văn phòng": ["ghế ngồi làm việc", "nội thất văn phòng", "đồ dùng công ty"]
   Ví dụ tốt cho nhóm "phở/bún":       ["món nước", "đồ ăn sáng", "bún phở"]
   Ví dụ tốt cho nhóm "đồng hồ":       ["đồng hồ", "phụ kiện thời trang", "quà tặng nam"]

══════════════════════════════════════════════
ĐỊNH DẠNG OUTPUT
══════════════════════════════════════════════
JSON array THUẦN TÚY, không markdown, không text thừa.
Mỗi sản phẩm (idx) xuất hiện ĐÚNG {n} object có "type":"specific"
và ĐÚNG {v} object có "type":"vague":

[
  {{"idx": 0, "type": "specific", "query": "...", "intent": "use_case"}},
  {{"idx": 0, "type": "specific", "query": "...", "intent": "feature"}},
  ... (tổng {n} specific cho idx=0)
  {{"idx": 0, "type": "vague",    "query": "..."}},
  {{"idx": 0, "type": "vague",    "query": "..."}},
  {{"idx": 0, "type": "vague",    "query": "..."}},
  {{"idx": 1, "type": "specific", "query": "...", "intent": "use_case"}},
  ...
]
Tổng: {total_objects} object ({n_products} sp × ({n} specific + {v} vague)).

DANH SÁCH SẢN PHẨM:
{products_block}"""


def build_prompt(products: List[Dict]) -> str:
    blocks = []
    for i, p in enumerate(products):
        desc = (p.get("description") or "")[:300].strip()
        blocks.append(
            f"[idx={i}] product_id={p['product_id']}\n"
            f"  Tên: {p['product_name']}\n"
            f"  Danh mục (chỉ dùng làm gợi ý, KHÔNG copy vào vague_anchor): {p.get('category_name', '')}\n"
            f"  Thương hiệu: {p.get('brand', '')}\n"
            f"  Mô tả: {desc}"
        )
    n, v, np_ = QUERIES_PER_PRODUCT, VAGUE_PER_PRODUCT, len(products)
    return PROMPT_TEMPLATE.format(
        n=n, v=v, n_products=np_,
        total_objects=np_ * (n + v),
        products_block="\n\n".join(blocks),
    )


# ---------------------------------------------------------------------------
# Validate dấu tiếng Việt
# ---------------------------------------------------------------------------
_VI_DIACRITIC = set(
    "àáảãạăắặẳẵấầẩẫậâèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẮẶẲẴẤẦẨẪẬÂÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ"
)

def _diacritic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c in _VI_DIACRITIC) / len(letters)

def has_diacritics(query: str, min_ratio: float = 0.15) -> bool:
    """True nếu query có đủ dấu. Bỏ qua nếu chủ yếu là tiếng Anh/số."""
    letters = [c for c in query if c.isalpha()]
    if not letters:
        return True
    ascii_ratio = sum(1 for c in letters if c.isascii()) / len(letters)
    if ascii_ratio > 0.7:
        return True
    return _diacritic_ratio(query) >= min_ratio

def validate_and_filter(
    pid_to_queries: Dict[str, List[str]]
) -> Tuple[Dict[str, List[str]], List[str]]:
    clean: Dict[str, List[str]] = {}
    bad_pids: List[str] = []
    for pid, queries in pid_to_queries.items():
        valid   = [q for q in queries if has_diacritics(q)]
        dropped = [q for q in queries if not has_diacritics(q)]
        if dropped:
            log.debug("pid=%s bỏ %d query thiếu dấu: %s", pid, len(dropped), dropped[:2])
        clean[pid] = valid
        if len(valid) < MIN_VALID_PER_PRODUCT:
            bad_pids.append(pid)
    return clean, bad_pids


# ---------------------------------------------------------------------------
# Augmentation — thêm query không dấu
# ---------------------------------------------------------------------------
import unicodedata as _unicodedata
import random as _random

NO_DIACRITIC_RATIO = 0.3

def _strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = _unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not _unicodedata.combining(c))

def augment_no_diacritics(anchors: list, ratio: float = NO_DIACRITIC_RATIO, seed=None) -> list:
    """Thêm ~30% phiên bản không dấu vào cuối list."""
    if seed is not None:
        _random.seed(seed)
    extra = []
    for q in anchors:
        if _random.random() < ratio:
            no_dia = _strip_diacritics(q)
            if no_dia != q:
                extra.append(no_dia)
    return anchors + extra


# ---------------------------------------------------------------------------
# Fallback vague anchors từ category_name (dùng khi LLM không sinh được)
# ---------------------------------------------------------------------------
def build_category_anchors_fallback(product: Dict) -> List[str]:
    """
    Fallback: normalize category_name thành dạng tự nhiên hơn.
    Chỉ dùng khi LLM không sinh được vague_anchors hợp lệ.
    """
    cat = str(product.get("category_name", "")).strip()
    if not cat or cat.lower() in ("nan", "unknown", ""):
        return []
    # Tách theo các separator phổ biến trong tên category database
    for sep in (" - ", " & ", "/", " và "):
        if sep in cat:
            parts = [p.strip().lower() for p in cat.split(sep) if p.strip()]
            seen, result = set(), []
            for a in parts:
                if a not in seen and len(a) > 1:
                    seen.add(a)
                    result.append(a)
            return result
    return [cat.lower()]


# ---------------------------------------------------------------------------
# LLM call + parse
# ---------------------------------------------------------------------------
def _extract_json(text: str):
    text = re.sub(r"```[a-zA-Z]*\n?", "", text.strip())
    text = re.sub(r"\n?```\s*$", "", text).strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    m = re.search(r"\[", text)
    if m:
        start, depth = m.start(), 0
        for i, ch in enumerate(text[start:], start):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
    return None


def call_llm(products: List[Dict], max_retries: int = 5) -> List[Dict]:
    prompt, last_err = build_prompt(products), None
    slot = acquire_slot()
    for attempt in range(max_retries):
        slot.sleep_to_respect_rate()
        try:
            resp = slot.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system",
                     "content": (
                         "Bạn chỉ trả lời bằng JSON array thuần túy, "
                         "không có markdown, không có text giải thích. "
                         "Tất cả query tiếng Việt PHẢI có dấu đầy đủ. "
                         "vague_anchors KHÔNG được copy nguyên tên category từ database."
                     )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.9,   # tăng lên 0.9 để vague_anchors đa dạng hơn giữa các sp
                top_p=0.95,
                max_tokens=8000,
                timeout=240,
            )
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("empty content")
            data = _extract_json(content)
            if isinstance(data, list) and data:
                return data
            last_err = f"shape sai: {type(data)}"
            log.warning("Attempt %d/%d parse fail | %s | content[:150]=%s",
                        attempt + 1, max_retries, last_err, content[:150])
        except Exception as e:
            last_err = str(e)[:200]
            wait = (10 + attempt * 10) if "429" in str(e) else (3 + attempt * 2)
            log.warning("Attempt %d/%d error: %s (sleep %ds)", attempt + 1, max_retries, e, wait)
            time.sleep(wait)
    log.warning("All retries failed for pids=%s: %s",
                [p["product_id"] for p in products], last_err)
    return []


def process_parsed(
    data: List[Dict], batch: List[Dict]
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Tách LLM output thành 2 dict riêng:
      specific_queries : {pid: [query cụ thể có dấu]}
      vague_queries    : {pid: [vague anchor tự nhiên từ LLM]}

    LLM output mỗi object có field "type": "specific" | "vague".
    """
    specific: Dict[str, List[str]] = {str(p["product_id"]): [] for p in batch}
    vague:    Dict[str, List[str]] = {str(p["product_id"]): [] for p in batch}

    for q in data:
        if not isinstance(q, dict):
            continue
        idx = q.get("idx")
        if not isinstance(idx, int) or not (0 <= idx < len(batch)):
            continue
        qt = str(q.get("query", "")).strip()
        if not qt:
            continue
        pid = str(batch[idx]["product_id"])
        qtype = str(q.get("type", "specific")).lower()
        if qtype == "vague":
            vague[pid].append(qt)
        else:
            specific[pid].append(qt)

    return specific, vague


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def load_done_ids() -> set:
    done = set()
    if not OUT_PATH.exists():
        return done
    with OUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                pid = str(json.loads(line.strip()).get("product_id", ""))
                if pid:
                    done.add(pid)
            except Exception:
                pass
    return done


def load_corpus() -> List[Dict]:
    import pandas as pd
    df = pd.read_csv(CORPUS_PATH, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for col in ("description", "brand", "category_name"):
        if col in df.columns:
            df[col] = df[col].fillna("")
    df["product_id"] = df["product_id"].astype(str)
    return df.drop_duplicates(subset=["product_id"], keep="first").to_dict("records")


def write_records(
    specific_queries: Dict[str, List[str]],
    vague_queries:    Dict[str, List[str]],
    lock: threading.Lock,
    pid_map: Dict[str, Dict],
) -> int:
    """
    Ghi records ra file:
      anchors       — specific query từ LLM + augment không dấu ~30%
      vague_anchors — vague query từ LLM (fallback: category_name nếu LLM trả về rỗng)
    """
    written = 0
    with lock:
        with OUT_PATH.open("a", encoding="utf-8") as f:
            for pid, anchors in specific_queries.items():
                if not anchors:
                    continue
                # Augment: thêm ~30% phiên bản không dấu cho specific queries
                anchors_aug = augment_no_diacritics(anchors)

                # Vague: ưu tiên LLM output, fallback về category nếu rỗng/thiếu dấu
                llm_vague = [q for q in vague_queries.get(pid, []) if has_diacritics(q)]
                if len(llm_vague) >= 2:
                    vague_final = llm_vague
                    source = "llm"
                else:
                    vague_final = build_category_anchors_fallback(pid_map.get(pid, {}))
                    source = "fallback"
                    if llm_vague:  # gộp nếu LLM có ít nhất 1 cái tốt
                        vague_final = llm_vague + [
                            v for v in vague_final if v not in llm_vague
                        ]
                    if source == "fallback":
                        log.debug("pid=%s dùng fallback vague_anchors", pid)

                f.write(json.dumps({
                    "product_id":   pid,
                    "anchors":      anchors_aug,
                    "vague_anchors": vague_final,
                    "_vague_source": source,   # metadata debug, có thể xóa sau
                }, ensure_ascii=False) + "\n")
                written += 1
    return written


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global KEY_SLOTS
    KEY_SLOTS = _build_key_slots()
    n_keys = len(KEY_SLOTS)

    products = load_corpus()
    log.info("Corpus: %d sản phẩm", len(products))

    done_ids = load_done_ids()
    log.info("Resume: bỏ qua %d sản phẩm đã có query", len(done_ids))

    pid_map = {str(p["product_id"]): p for p in products}
    pending = [p for p in products if str(p["product_id"]) not in done_ids]
    log.info("Pending: %d sản phẩm cần sinh query", len(pending))
    if not pending:
        log.info("Xong — không còn gì cần xử lý.")
        return

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    batches = [pending[i:i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)]

    # Tổng throughput = n_keys * EFFECTIVE_RPM_PER_KEY; workers = tổng chia 16
    total_effective_rpm = n_keys * EFFECTIVE_RPM_PER_KEY
    total_workers       = max(1, total_effective_rpm // 16)
    est_minutes = len(batches) * MIN_INTERVAL_PER_KEY / 60  # mỗi batch ~1 round-trip
    log.info(
        "Config: %d keys × %d RPM = %d effective RPM | workers=%d | %d batches | est ~%.0f min",
        n_keys, RPM_LIMIT_PER_KEY, total_effective_rpm,
        total_workers, len(batches), est_minutes,
    )

    success = fail = regen_total = 0
    t0 = time.time()

    def handle(
        data: List[Dict], batch: List[Dict]
    ) -> Tuple[int, List[str]]:
        """Parse → validate specific → ghi → trả về pids cần regen."""
        nonlocal regen_total
        specific, vague = process_parsed(data, batch)
        clean_specific, bad_pids = validate_and_filter(specific)

        # Ghi ngay sản phẩm đủ specific query hợp lệ
        good_specific = {pid: qs for pid, qs in clean_specific.items() if pid not in bad_pids}
        good_vague    = {pid: vague.get(pid, []) for pid in good_specific}
        written = write_records(good_specific, good_vague, write_lock, pid_map)

        if bad_pids:
            log.info("⚠ %d sp thiếu dấu cần regen: %s", len(bad_pids), bad_pids[:5])
            regen_total += len(bad_pids)

        return written, bad_pids

    # --- Main batch loop ---
    with ThreadPoolExecutor(max_workers=total_workers) as ex:
        futures = {ex.submit(call_llm, batch): batch for batch in batches}
        for fut in as_completed(futures):
            batch = futures[fut]
            try:
                data = fut.result()
            except Exception as e:
                log.error("Future error: %s", e)
                fail += len(batch)
                continue
            if not data:
                fail += len(batch)
                continue

            written, bad_pids = handle(data, batch)
            success += written

            # --- Regen loop cho sản phẩm thiếu dấu ---
            pids_to_regen = bad_pids
            for regen_round in range(1, MAX_REGEN_ROUNDS + 1):
                if not pids_to_regen:
                    break
                log.info("Regen round %d/%d cho %d sp",
                         regen_round, MAX_REGEN_ROUNDS, len(pids_to_regen))
                regen_prods = [pid_map[p] for p in pids_to_regen if p in pid_map]
                regen_batches = [regen_prods[i:i+BATCH_SIZE]
                                 for i in range(0, len(regen_prods), BATCH_SIZE)]
                still_bad = []
                for rb in regen_batches:
                    rdata = call_llm(rb)
                    if not rdata:
                        still_bad.extend([str(p["product_id"]) for p in rb])
                        continue
                    spec2, vague2 = process_parsed(rdata, rb)
                    clean2, bad2 = validate_and_filter(spec2)
                    good2 = {pid: qs for pid, qs in clean2.items() if pid not in bad2}
                    write_records(good2, {pid: vague2.get(pid,[]) for pid in good2},
                                  write_lock, pid_map)
                    success += len(good2)
                    # Hết round: ghi fallback cho những sp vẫn còn bad
                    if regen_round == MAX_REGEN_ROUNDS and bad2:
                        fallback_spec = {pid: clean2[pid] for pid in bad2 if clean2.get(pid)}
                        write_records(fallback_spec,
                                      {pid: vague2.get(pid,[]) for pid in fallback_spec},
                                      write_lock, pid_map)
                        log.warning("Ghi fallback cho pids=%s", list(bad2))
                    still_bad.extend(bad2)
                pids_to_regen = still_bad

            elapsed = time.time() - t0
            log.info("✓ +%d sp | tổng=%d/%d | regen=%d | %.1f sp/min | fail=%d",
                     written, success, len(pending),
                     regen_total, success / max(1, elapsed) * 60, fail)

    log.info("DONE. success=%d | fail=%d | regen=%d | %.0f min",
             success, fail, regen_total, (time.time() - t0) / 60)
    if fail:
        log.info("Tip: chạy lại để retry (resume tự động).")


if __name__ == "__main__":
    main()