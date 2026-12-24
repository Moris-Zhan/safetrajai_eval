# 作業流程：GitHub、Hugging Face 與 Roboflow

## GitHub 推送流程（GitHub Push Workflow）

（原 GITHUB_PUSH_WORKFLOW.md）

> 整理日期：2026-10-08
> 依據：2026-10-06～10-08 首次把專案推到 GitHub 的過程與決策。

---

### 0. 現況

| 項目 | 設定 |
|---|---|
| 遠端 repo | `https://github.com/Moris-Zhan/safetrajai_eval`（**Private**） |
| remote | `origin` |
| 分支 | 只有 `main`；本機 `main` 追蹤 `origin/main`（原本叫 `master`，已改名） |
| 開發方式 | 直接在 `main` 上 commit 後 push，不開 feature branch、不走 PR |
| 驗證工具 | GitHub CLI（`gh`），裝在 conda base：`/root/miniconda3/bin/gh`（**不在 PATH**，要用完整路徑） |
| 憑證 | `gh auth login`（瀏覽器 device code、HTTPS），再用 `gh auth setup-git` 交給 git 使用；token 以明文存在 `/root/.config/gh/hosts.yml` |
| 授權 | 遠端 Initial commit 帶進的 MIT `LICENSE` 與 `README.md` 已合併保留 |

---

### 1. 日常推送

```bash
cd /mnt/moris/Dcoker_Project/Project/safetrajai_eval
conda activate track_eval

# 1. commit 前先跑測試
python -m pytest -q

# 2. 看 diff 摘要，只 add 這次要提交的檔案（不要用 git add -A）
git status
git diff --stat
git add <files...>
git commit          # 英文、conventional commits 格式

# 3. 推送
git push            # 已設定追蹤，等同 git push origin main
```

推送後確認本機和遠端指到同一個 commit：

```bash
git status -sb                  # 應顯示 main...origin/main，沒有 ahead/behind
git ls-remote origin main       # hash 應與 git rev-parse HEAD 相同
```

---

### 2. 禁止事項

| 不要做 | 原因 |
|---|---|
| `git push --all`／`--mirror` | 本機有 Codex checkpoint ref（`refs/codex/...`），它引用了 `sumo.zip`（1.77 GB）與 `SSAM.zip`（283 MB）。這兩個檔案超過 GitHub 單檔 100 MB 上限，推送會被拒絕。**只推 `main`。** |
| `git rebase` 已推送的歷史、`git push --force` | 已推送的 commit 被改寫後，遠端與本機會分岔，必須 force push 才能同步。另外，smoke 測試會用 `tests/golden/BASE_COMMIT`（`9c6414b`，`main` 之前 32 個 commit）的 hash，以 `git show` 讀回凍結的 tracker 方法；只要改寫到這個 commit 或更早的歷史，hash 就會失效，AST 檢查也會失敗。 |
| 把 `dataset/`、`models/`、`runs/` 加進 git | 這些目錄已在 gitignore 中（權重、影片、實驗輸出，檔案數以百萬計），而且位於掛載磁碟，不能做大量 I/O。 |
| 推送前全量掃描這些資料目錄 | 見 CLAUDE.md「禁止大量 I/O」；推送前的檢查只看 git 物件（下一節）。 |

---

### 3. 推送前檢查（大檔與機密）

只檢查 `main` 能追溯到的 git 物件，不讀取資料目錄：

```bash
# main 上最大的檔案（GitHub 單檔上限 100 MB，超過 50 MB 會警告）
git rev-list --objects main \
  | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' \
  | awk '$1=="blob"' | sort -k2 -n -r | head -5

# 常見的 token／私鑰格式
git grep -nIE "(ghp_[A-Za-z0-9]{30,}|github_pat_|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY)" -- . ':!utils/modules/_vendor'
```

2026-10-08 首次推送時：`main` 共 109 個 commit、8.2 MB，最大單檔 0.2 MB，沒有找到機密資料。

---

### 4. 在新機器上重新設定

```bash
# 1. 安裝 gh（裝在 conda base，不碰 track_eval）
conda install -y -n base -c conda-forge gh

# 2. 登入：會顯示 8 碼代碼，到 https://github.com/login/device 輸入
/root/miniconda3/bin/gh auth login -h github.com -p https -w

# 3. 讓 git 使用 gh 的憑證
/root/miniconda3/bin/gh auth setup-git

# 4. 確認 repo 仍是 private
/root/miniconda3/bin/gh repo view Moris-Zhan/safetrajai_eval --json visibility,defaultBranchRef

# 5. 取得程式碼
git clone https://github.com/Moris-Zhan/safetrajai_eval.git
```

注意事項：

- **登入必須由你在終端機互動完成**。在 Claude Code 裡用 `! <指令>` 執行；如果 120 秒內沒有完成授權，指令會被移到背景，重新執行一次即可，記得停掉殘留的背景程序。
- 容器裡沒有剪貼簿工具，`gh` 會顯示「Failed to copy one-time code」，直接手動抄寫代碼即可。
- clone 下來的只有程式碼。資料、權重與實驗輸出（`dataset/`、`models/`、`runs/`）都不在 repo 裡，需要另外準備；安裝方式見 CLAUDE.md（conda env `track_eval`、`pip install -e . --no-deps`）。

---

### 5. 首次推送紀錄（2026-10-08）

1. 安裝 `gh` 2.102.0 到 conda base，以 `Moris-Zhan` 身分登入，token 權限為 `repo`、`gist`、`read:org`。
2. 確認 repo 是 private 時發現遠端並非空的：有一個 GitHub 自動產生的 `Initial commit`（`c360d90`：Python 範本 `.gitignore`、MIT `LICENSE`、`README.md`），與本機歷史沒有共同祖先。
3. 為了不改變本機 commit hash（`BASE_COMMIT` 依賴），不用 rebase 也不 force push，改為：
   ```bash
   git branch -m master main
   git merge --no-commit --no-ff --allow-unrelated-histories origin/main
   git checkout --ours .gitignore      # 保留專案自己的 .gitignore
   git add .gitignore
   python -m pytest -q                 # 368 passed、11 skipped
   git commit                          # 51f8281 chore: merge GitHub initial commit with LICENSE and README
   git push -u origin main
   ```
4. 結果：遠端 `main` 與本機同為 `51f8281`，預設分支 `main`，visibility `PRIVATE`。

## Hugging Face 資料上傳流程（HF Private Repo Upload Workflow）

（原 HF_UPLOAD_WORKFLOW.md）

> 整理日期：2026-10-08
> 依據：2026-10-08 把評估 GT 上傳到 HF private repo 的過程與決策。GitHub 的程式碼推送見 [GitHub 推送流程](#github-推送流程github-push-workflow)。

---

### 0. 現況

| 項目 | 設定 |
|---|---|
| HF 帳號 | `Moris555`（免費方案，private 儲存空間上限 **100 GB**） |
| 已上傳 | `Moris555/safetrajai-eval`（**private** dataset repo）：C000025 人工 GT，commit `cc5fbd7`，tag `gt-2026-09-23` |
| 本機 CLI | `track_eval` env 的 `huggingface_hub` 0.36.2：`/root/miniconda3/envs/track_eval/bin/hf` |
| 目前使用的 token | `Moris555` 的 fine-grained token，需要 `repo.write` 權限 |
| 其他帳號 | `moris1234fff` 的 token 是別的專案用的，仍保留在 `hf auth list` 中，要用時以 `hf auth switch` 切換 |

---

### 1. 哪些資料上傳、哪些不上傳

| 資料 | 大小 | 決定 | 原因 |
|---|---:|---|---|
| `dataset/track/cctv_all8/annotations_all8`、`mot_annotations_all8`（C000025 人工 GT，舊版面；2026-12-23 起本機正式版本是 `cctv_all8_v1/`，尚未上傳） | 0.14 GB | ✅ **已上傳**（歷史 tag `gt-2026-09-23`） | 人工標註無法重新產生，而且是所有驗收的基準 |
| `dataset/track/cctv_all8_subsets/`（tune／holdout，舊版面） | — | ✅ 歷史上以 `subsets.yaml` 記錄（本機沒有這個檔；v1 以 `splits/*.txt` 取代） | 舊版面的本機是 symlink，HF repo 不保存 symlink |
| `dataset/raw/videos/C000025/` | 11 MB | ✅ 已上傳（放在 eval repo） | 評估鏡頭的完整影片 |
| `dataset/track/cctv_all8/temp/` | 0.32 GB | ❌ 不上傳 | 已隔離（DO_NOT_USE） |
| `dataset/raw/videos/C000026/` | 0.07 GB | ❌ 不上傳 | 與評估鏡頭同一路口，刻意排除（使用者決定） |
| `dataset/raw/videos/` 9 支來源鏡頭 | 10.8 GB | ⏸ 先不上傳 | 可以重新向來源取得 |
| `dataset/reid/`（manifest、打包檔、排除清單）與模型權重 | v3 打包檔約 0.62 GB | ✅ **2026-10-08 已授權上傳目前快照** | 已備份 v2／v3 packs 與六組模型；change 的文件收尾仍未完成 |
| `dataset/reports/reid/` | 0.2 GB | ✅ CSV／fragment features 已上傳 | 大多可以重新產生 |
| `dataset/reid/crops/`（28.8 萬張裁切） | — | ❌ **不逐檔上傳** | 超過 HF 每個 repo 的檔案數限制，而且等於把掛載磁碟整個讀一遍 |

資料授權：CCTV 畫面允許存放在 HF（2026-10-08 使用者確認）。

---

### 2. Repo 規劃

評估資料與訓練資料**放在不同的 repo**，跟本機的 `role: eval`／`role: source` 一致，避免訓練程式誤讀評估鏡頭：

```
Moris555/safetrajai-eval     ← C000025 人工 GT、subsets.yaml（歷史 tag 的舊版面）、C000025 完整影片（已建立）
Moris555/safetrajai-source   ← 之後的 Re-ID manifest、打包檔、模型權重（已建立；2026-10-08 上傳完成）
```

`safetrajai-eval` tag `gt-2026-09-23` 的結構（舊版面；v1 的 `splits/*.txt` 取代 `subsets.yaml`，v1 上傳前請先與使用者確認）：

```
annotations_all8/annotation_<seq>/...        (900 個檔案)
mot_annotations_all8/mot_annotation_<seq>/... (454 個檔案：gt/gt.txt、img1/*.jpg、seqinfo.ini)
subsets.yaml                                  (tune 4 支、holdout 2 支)
videos/C000025/<seq>.mp4
```

---

### 3. HF 的限制

| 項目 | 限制 |
|---|---|
| Private 儲存空間 | 免費 100 GB；PRO（US$9／月）1 TB，超出按 US$18／TB／月計費 |
| 每個 repo 的檔案數 | 建議少於 10 萬 |
| 每個資料夾的檔案數 | 最多 1 萬 |
| 單一檔案 | 建議小於 200 GB，硬上限 500 GB |

大量小檔（例如 Re-ID 裁切）要先打包成 tar 分片（WebDataset），或直接上傳 `pack_manifest.py` 產生的打包檔，不要逐檔上傳。

來源：[Hugging Face Hub — Storage limits](https://huggingface.co/docs/hub/en/storage-limits)

---

### 4. 登入

#### 4.1 建立 token

到 https://huggingface.co/settings/tokens（以 `Moris555` 登入）建立 **Fine-grained** token，勾選：

- **Write access to contents/settings of all repos under your personal namespace**

只有讀取權限（`repo.content.read`）的 token 無法建立 repo，也無法上傳。權限可以事後用 **⋮ → Edit permissions** 修改，token 字串不變，不需要重新登入。

#### 4.2 登入 CLI

**必須在真正的終端機執行**（`docker exec -it` 或 SSH 進入這台機器）：

```bash
/root/miniconda3/envs/track_eval/bin/hf auth login
# 貼上 token；詢問 "Add token as git credential?" 時回答 n
```

- Claude Code 的 `! <指令>` **沒有 TTY**，`hf auth login` 讀取 token 時會出現 `EOFError` 而失敗。不要改用 `--token hf_xxx` 在 `!` 裡登入，token 會以明碼留在對話紀錄裡。
- 回答 n 是為了讓 HF 不寫入 git 憑證；上傳走 HTTP API，不需要 git 憑證，也不會影響 GitHub 的憑證。
- 新 token 會加入清單並成為目前使用的帳號，原本的 token 會保留。

#### 4.3 上傳前確認帳號與權限

```bash
conda activate track_eval
python - <<'EOF'
from huggingface_hub import HfApi
w = HfApi().whoami(); a = w["auth"]["accessToken"]
perms = [p for s in a.get("fineGrained", {}).get("scoped", [])
         if s.get("entity", {}).get("name") == "Moris555" for p in s.get("permissions", [])]
print(w["name"], perms)
assert w["name"] == "Moris555" and "repo.write" in perms
EOF
```

帳號不是 `Moris555`，或沒有 `repo.write` 時，**停下來，不要上傳**。

---

### 5. 上傳流程

所有指令都在 `dataset/` 目錄下、`track_eval` 環境中執行。

#### 5.1 建立 private repo，並確認是 private

```python
from huggingface_hub import HfApi
api = HfApi(); repo = "Moris555/<repo>"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=False)
assert api.repo_info(repo, repo_type="dataset").private is True
```

#### 5.2 一次 commit 上傳（直接從原處讀取，不複製）

```python
import os
from huggingface_hub import HfApi, CommitOperationAdd
api = HfApi(); repo = "Moris555/safetrajai-eval"
ops = []
for src in ["eval/cctv_all8/annotations_all8", "eval/cctv_all8/mot_annotations_all8"]:
    dst = os.path.basename(src)
    for root, _, files in os.walk(src):
        for f in files:
            p = os.path.join(root, f)
            ops.append(CommitOperationAdd(path_in_repo=os.path.join(dst, os.path.relpath(p, src)),
                                          path_or_fileobj=p))
# 單一檔案：影片、subsets.yaml 等
ops.append(CommitOperationAdd(path_in_repo="subsets.yaml", path_or_fileobj="<path>/subsets.yaml"))
api.create_commit(repo, repo_type="dataset", operations=ops, commit_message="<message>")
```

2026-10-08 的實際結果：1,356 個檔案、150 MB，一次 commit，約 50 秒。

#### 5.3 比對檔案清單與大小（不算 hash）

```python
info = api.repo_info(repo, repo_type="dataset", files_metadata=True)
remote = {s.rfilename: s.size for s in info.siblings if s.rfilename != ".gitattributes"}
# local = {repo 內路徑: os.path.getsize(本機路徑)}，與 5.2 用同樣的方式組出
assert set(local) == set(remote) and all(local[k] == remote[k] for k in local)
```

依 CLAUDE.md「禁止大量 I/O」，只比對路徑清單和檔案大小，不對掛載磁碟上的檔案做全量 checksum。

#### 5.4 打 tag 固定版本

比對一致後才打 tag：

```python
api.create_tag(repo, repo_type="dataset", tag="gt-2026-09-23", revision=info.sha,
               tag_message="C000025 human GT as fixed on 2026-09-23")
```

人工 GT 依規定不可修改，以後讀取評估資料一律指定這個 tag（`revision="gt-2026-09-23"`）。

---

### 6. 下載使用

```python
from huggingface_hub import snapshot_download
path = snapshot_download("Moris555/safetrajai-eval", repo_type="dataset",
                         revision="gt-2026-09-23", local_dir="<目標路徑>")
```

下載舊版面後放回 `dataset/track/cctv_all8/`，再依 [`hf-restore.md`](hf-restore.md) 的 2.3 重建子集 symlink，執行 `document/tracking/scripts/migrate/migrate_track_dataset.py --apply` 轉成 `dataset/track/cctv_all8_v1/`。

---

### 7. Re-ID 資料上傳規劃（已於 2026-10-08 執行，結果見第 8 節）

條件：使用者確認 Re-ID 資料已全部完成。

- 上傳的單位是**資料集版本**：`dataset/reid/<version>/splits/`（`manifest.csv`、`split_rules.yaml`、`summary.json`；2026-12-23 起的本機版面，HF 上的舊路徑見下方）、`~/.cache/safetrajai/reid_packs/<version>/` 打包檔、`dataset/reid/<version>/metadata/` 的 `auto_exclusions.csv`、`exclusions.csv`、`fragment_merges.csv`，以及對應的 `models/class_reid_weights/<run>/`（`model.pt`、`train_record.json`）。
- 打包檔在本機快取（不在掛載磁碟上），直接上傳它就不必再讀一次 `crops/`。
- 放在 `safetrajai-source`，不要放進 `safetrajai-eval`；每個版本打一個 tag（例如 `reid-v3`）。
- 評估鏡頭（C000025）和 C000026 不能出現在這個 repo。


### 8. Re-ID 私人備份完成紀錄（2026-10-08）

使用者明確授權將 91 個檔案（約 2.13 GB）上傳至 `Moris555/safetrajai-source` 私人 dataset repo 並建立版本標籤。

- Repo：[Moris555/safetrajai-source](https://huggingface.co/datasets/Moris555/safetrajai-source)
- Commit：`30b13cbcb56f5b84069163d9eacd2e2821331591`
- 檔案：91 個，共 2,129,317,756 bytes（不含 Hub 管理的 `.gitattributes`）。
- 已確認 `private=True`，遠端路徑集合與逐檔大小完全符合上傳清單。
- Tags：`reid-v2`、`reid-v3`、`reid-v3-2026-10-08`，全部指向同一份包含兩個版本的完整快照，不是各版本的篩選視圖。
- 實作來源 commit：`f723ba0`；GitHub 的程式碼、OpenSpec 結果與當時文件已推送至 `8db4ce2`。

#### 上傳內容

- `dataset/reid/splits/{v1,v2,v3}/`（2026-10-08 當時的舊版面；2026-12-23 起本機為 `dataset/reid/<v>/splits/`，下次上傳依新版面）：manifest、split_rules、summary。v1 只保存歷史 metadata，沒有現成影像 pack。
- `reid_packs/{v2,v3}/`：既有 `crops.bin`、`index.csv`、`pack.json`。未重讀原始裁切影像。
- `dataset/reid/crops/_index/`：39 份來源框座標索引，用於干擾物取樣。
- 排除與合併清單：`auto_exclusions.csv`、`exclusions.csv`、`fragment_merges.csv`。
- `dataset/reports/reid/` 的品質／抽查 CSV 與 `fragment_features.npz`；不含可重建的 HTML／review assets。
- 九個來源鏡頭的 ROI，以及 reid_crops、reid_split、fragment_merge 設定。
- 六組 `model.pt`／`train_record.json`：`dinov2s_v2`、`dinov2s_v3`、`dinov2s_v3_lowres`、`dinov2s_v3_distractor`、`dinov2s_v3_both`、`dinov2s_v3_seed1`。
- HF README 與 `inventory.json`（檔案路徑及大小）。

上傳前已確認 v2／v3 pack 索引與 manifest 的路徑、列數一致，offset 在檔案大小範圍內；manifest 與裁切 metadata 只有九個來源鏡頭。C000025 評估影像／GT、C000026、原始影片、temp 隔離資料、冒煙與 OOM 權重未上傳。

新候選未通過外觀分離度關卡，備份不代表通過追蹤驗收或批准部署；追蹤 config 維持不變。

#### 下載與還原

登入可存取私人 repo 的帳號後：

```python
from huggingface_hub import snapshot_download
snapshot_download(
    "Moris555/safetrajai-source",
    repo_type="dataset",
    revision="reid-v3-2026-10-08",
    local_dir="<download-dir>",
)
```

將 `dataset/`、`models/` 與所需的來源 `config/` 放回對應專案位置；`reid_packs/{v2,v3}/` 放到 `~/.cache/safetrajai/reid_packs/{v2,v3}/`。訓練讀取 pack，不需重新執行 `pack_manifest.py`。v3 pack 自成一份完整資料，不依赖 v2 pack；train_record 中的絕對路徑是原機器的歷史紀錄。

## Roboflow

（原 Roboflow.md）

### 最簡單做法：OAuth 登入

如果你的 Claude Code 是近期版本，我建議直接使用 OAuth，不需要把 API Key 寫進設定。

在 PowerShell / CMD / Linux Terminal 執行：

<pre class="overflow-visible! px-0!" data-start="385" data-end="466"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-(--code-block-surface) corner-superellipse/1.1 overflow-clip rounded-3xl [--code-block-surface:var(--bg-elevated-secondary)] dark:[--code-block-surface:var(--composer-surface-primary)] lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼs ͼ16"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>claude mcp add </span><span class="ͼ12">--transport</span><span> http roboflow https://mcp.roboflow.com/mcp</span></code></pre></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></div></div></div></pre>

接著啟動：

<pre class="overflow-visible! px-0!" data-start="475" data-end="493"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-(--code-block-surface) corner-superellipse/1.1 overflow-clip rounded-3xl [--code-block-surface:var(--bg-elevated-secondary)] dark:[--code-block-surface:var(--composer-surface-primary)] lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼs ͼ16"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>claude</span></code></pre></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></div></div></div></pre>

在 Claude Code 裡輸入：

<pre class="overflow-visible! px-0!" data-start="515" data-end="531"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-(--code-block-surface) corner-superellipse/1.1 overflow-clip rounded-3xl [--code-block-surface:var(--bg-elevated-secondary)] dark:[--code-block-surface:var(--composer-surface-primary)] lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼs ͼ16"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>/mcp</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></div></pre>

選擇：

<pre class="overflow-visible! px-0!" data-start="538" data-end="558"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-(--code-block-surface) corner-superellipse/1.1 overflow-clip rounded-3xl [--code-block-surface:var(--bg-elevated-secondary)] dark:[--code-block-surface:var(--composer-surface-primary)] lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼs ͼ16"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>roboflow</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></div></pre>

瀏覽器會跳出 Roboflow 授權頁面，登入後選擇 Workspace 並授權即可。Roboflow 目前官方 Playground 的 Claude Code 指引也是採這種方式。

然後確認：

<pre class="overflow-visible! px-0!" data-start="698" data-end="725"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-(--code-block-surface) corner-superellipse/1.1 overflow-clip rounded-3xl [--code-block-surface:var(--bg-elevated-secondary)] dark:[--code-block-surface:var(--composer-surface-primary)] lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼs ͼ16"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>claude mcp list</span></code></pre></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></div></div></div></pre>

正常情況應該會看到類似：

<pre class="overflow-visible! px-0!" data-start="741" data-end="791"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-(--code-block-surface) corner-superellipse/1.1 overflow-clip rounded-3xl [--code-block-surface:var(--bg-elevated-secondary)] dark:[--code-block-surface:var(--composer-surface-primary)] lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼs ͼ16"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>roboflow: https://mcp.roboflow.com/mcp</span></code></pre></div></div></div></div></div></div></div></div></div></div></div></div></div></pre>


| 名稱                | 類型                   | 連結                                                                                                                                                         | 與自動標註的關係                                                                                                                                      | Base / Foundation Model                                      | 本地部署                                         | 適合你的用途                                                                |
| ------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------ | --------------------------------------------------------------------------- |
| `data-labeling`   | 通用 Agent Skill       | [Skill 頁面](https://agentmods.dev/skills/seb1n/awesome-ai-agent-skills/data-labeling)｜[Skills 集合 GitHub](https://github.com/seb1n/awesome-ai-agent-skills) | 提供資料標註 workflow：標註 schema、pre-label、人工 review、品質控管、資料匯出等；需自行接模型或標註平台                                              | 非綁定；可串 YOLO、Grounding DINO、SAM、VLM、Label Studio 等 | 可，取決於你串接的模型與工具                     | 適合作為你自訂`auto-label-cctv`Skill 的起點                               |
| FiftyOne Skills     | Agent Skill repository | [GitHub](https://github.com/voxel51/fiftyone-skills)｜[Skill 開發文件](https://docs.voxel51.com/agents/developing_skills.html)                                 | FiftyOne 的 Skills 以`SKILL.md`指導 Agent 透過 MCP 與 80+ operators 執行資料集操作；可自訂自動標註、篩選低信心樣本、重複影像檢查與資料清理 workflow | 非固定，依你在 operator / workflow 中接入的模型              | 可；FiftyOne 開源核心可本地執行                  | 很適合建立可重現的資料集處理與評估流程                                      |
| Roboflow MCP Server | MCP 工具整合           | [Computer Vision MCP 介紹](https://blog.roboflow.com/computer-vision-mcp-server/)｜[Agent 操作範例](https://blog.roboflow.com/auto-label-with-gpt-6-astra/)    | Claude Code、Codex、Cursor 等 MCP Agent 可直接以自然語言操作 Roboflow 的資料上傳、標註、訓練與視覺任務                                                | 取決於 Roboflow Auto Label 所選模型                          | 否，Agent 控制端可本地，但標註作業在 Roboflow 端 | 若你想把 Claude Code 變成「下 prompt 後自動建立與標註專案」的控制層，很適合 |
