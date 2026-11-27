"""Cau hinh chung cho toan bo pipeline thu thap du lieu (sua tai day, khong sua trong tung script)."""
from pathlib import Path

# ---------------------------------------------------------------- Thu muc
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
LOGS = DATA / "logs"

# ---------------------------------------------------------------- Khoang thoi gian
START_DATE = "2020-01-01"          # bao gom
END_DATE = "2026-10-01"            # khong bao gom  -> Q1/2020 ... Q3/2026
LOCKED_QUARTERS = ["2026Q2", "2026Q3"]   # tap test khoa, chi mo 1 lan o cuoi
HELDOUT_PERCENT = 20               # % eTLD+1 dua vao H_i (test giu lai), co dinh moi quy
VAL_PERCENT = 10                   # % eTLD+1 dua vao validation (chon nguong, early stopping)
SPLIT_SALT = "phishdrift-2026"     # doi salt => doi cach chia; giu co dinh suot nghien cuu
RANDOM_SEED = 2026

# ---------------------------------------------------------------- HTTP chung
USER_AGENT = "HOU-PhishDrift-Research/1.0 (academic research; contact via project page)"
HTTP_TIMEOUT = 60                  # giay
HTTP_MAX_RETRIES = 6

# ---------------------------------------------------------------- PhishStats
PHISHSTATS_API = "https://api.phishstats.info/api/phishing"
PHISHSTATS_API_KEY_ENV = "PHISHSTATS_API_KEY"   # khong bat buoc; dat bien moi truong neu co key
PHISHSTATS_PAGE_SIZE = 100
PHISHSTATS_SLEEP = 2.0             # giay giua 2 request (lich su, tranh bi chan)
PHISHSTATS_WINDOW_DAYS = 7         # chia truy van theo tuan de trang ngan
PHISHSTATS_MAX_PER_WINDOW = 2000   # tran so ban ghi moi tuan (None = lay het)
# Mau menh de loc theo ngay. Neu probe bao loi voi 'gte', doi sang 'gt'.
PHISHSTATS_WHERE = "(date,gte,{start})~and(date,lt,{end})"
PHISHSTATS_MIN_SCORE = None        # None = giu het; chon nguong sau khi xem phan phoi score (buoc 05 in ra)

# ---------------------------------------------------------------- JPCERT/CC
JPCERT_REPO = "JPCERTCC/phishurl-list"
JPCERT_YEARS = list(range(2020, 2027))
GITHUB_TOKEN_ENV = "GITHUB_TOKEN"  # khong bat buoc; tang gioi han GitHub API

# ---------------------------------------------------------------- Tranco
TRANCO_TOP_N = 100_000             # lay top-N moi danh sach
TRANCO_CACHE = RAW / "tranco" / ".cache"

# ---------------------------------------------------------------- Common Crawl
CC_COLLINFO = "https://index.commoncrawl.org/collinfo.json"
CC_DOMAINS_PER_QUARTER = 1000      # so domain benign lay moi quy
CC_URLS_PER_DOMAIN = 8             # so URL toi da moi domain
CC_CDX_LIMIT = 300                 # so capture toi da doc moi domain
CC_SLEEP = 1.0                     # giay giua 2 request toi index server
CC_RETRIES = 3                     # so lan thu lai moi request; loi thi bo qua domain do
CC_MAX_CONSECUTIVE_FAILS = 20      # loi lien tiep chung nay thi dung (may chu qua tai)
CC_NONROOT_RATIO = 0.8             # ti le URL co path (khong phai trang chu)

# ---------------------------------------------------------------- Common Crawl - phuong an B (Parquet)
CCP_DATA_BASE = "https://data.commoncrawl.org/"
CCP_FILES_PER_CRAWL = 9            # so file Parquet doc moi quy (o phan vi co dinh 10%..90%)
CCP_MAX_DOMAINS_PER_QUARTER = 1000 # tran so domain benign moi quy
CCP_URLS_PER_DOMAIN = 40           # kho lon cho buoc 5 lay mau khop cau truc (sau do tran 20/eTLD+1)

# ---------------------------------------------------------------- Lam sach
MAX_PER_ETLD1_PER_QUARTER = 20     # tran URL / eTLD+1 / quy
MAX_PER_TEMPLATE_PER_QUARTER = 50  # tran URL phishing / khuon path chien dich / quy
MATCH_STRUCTURE = True             # lay mau benign khop (URL chi co domain x do dai) voi phishing
MATCH_STRICT = False               # True: giam tong benign de khop chinh xac; False: lay toi da
BENIGN_MAX_TLD_SHARE = 0.10  # moi duoi ten mien (tru ngoai le) <= 10% benign moi quy
BENIGN_TLD_EXEMPT = ["com"]  # duoi khong bi tran (chiem da so web that)

# ---------------------------------------------------------------- Benign trang chu (buoc 4c)
TROOT_PER_QUARTER = 16000          # 4 tang thu hang x 4000 (tang 1-1k toi da 1000)
TROOT_WWW_RATIO = 0.5              # tao ca 2 dang co/khong 'www.' de buoc 5 khop theo phishing
MIN_URL_LEN = 10
