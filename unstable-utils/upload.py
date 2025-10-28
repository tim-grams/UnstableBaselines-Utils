import os
import re
from pathlib import Path
from huggingface_hub import HfApi, create_repo, upload_folder, whoami

# -------------------------
# USER CONFIG
# -------------------------
CHECKPOINTS_DIR = Path("/work/tgrams/ppo/UnstableBaselines/outputs/2025-10-14/17-42-40/Battleship-4B-Base/checkpoints")
REPO_ID         = "tim-grams/Qwen3-4B-Base-Battleship"   # e.g., "tgrams/battleship-4b-lora"
PRIVATE         = False                                       # set True if you want a private repo
EVERY_N         = 20                                           # upload every Nth checkpoint as a named revision
TAG_PREFIX      = "iter-"                                      # tag names will be like iter-100, iter-120, ...
# -------------------------

api = HfApi()

# Ensure you’re logged in via `huggingface-cli login` or HUGGINGFACE_HUB_TOKEN env var
try:
    _ = whoami()
except Exception as e:
    raise SystemExit("❌ Not logged in to Hugging Face. Run `huggingface-cli login` or set HUGGINGFACE_HUB_TOKEN.") from e

# Create the repo if it doesn’t exist
try:
    create_repo(repo_id=REPO_ID, private=PRIVATE, repo_type="model", exist_ok=True)
    print(f"✅ Using repo: {REPO_ID}")
except Exception as e:
    raise SystemExit(f"❌ Could not create/use repo {REPO_ID}: {e}")

# Collect checkpoint dirs named like iteration-123
pat = re.compile(r"^iteration-(\d+)$")
candidates = []
for name in os.listdir(CHECKPOINTS_DIR):
    m = pat.match(name)
    if m and (CHECKPOINTS_DIR / name).is_dir():
        candidates.append( (int(m.group(1)), name) )

if not candidates:
    raise SystemExit(f"❌ No checkpoint folders matching 'iteration-<num>' in {CHECKPOINTS_DIR}")

# Sort by numeric iteration
candidates.sort(key=lambda x: x[0])

# Choose every Nth + ensure latest is present at the end
selected = [name for (i, name) in candidates if i % EVERY_N == 0]
latest_name = candidates[-1][1]
if latest_name not in selected:
    selected.append(latest_name)  # ensure the very latest will end up as main

def last_commit_sha(repo_id: str, revision: str = "main") -> str:
    commits = api.list_repo_commits(repo_id=repo_id, revision=revision, repo_type="model")
    if not commits:
        raise RuntimeError("No commits found after upload.")
    return commits[0].commit_id  # newest first

# Upload each selected checkpoint as the *entire* repo state
# For each upload:
#   - we replace repo contents (delete_patterns=["*"])
#   - commit
#   - create a tag like iter-100 pointing to that exact commit
#
# By uploading in ascending order and leaving the latest for last,
# the repo's default branch (main) will point to the latest checkpoint.
for idx, folder_name in enumerate(selected):
    folder_path = CHECKPOINTS_DIR / folder_name
    iter_num = int(folder_name.split("-")[1])
    commit_msg = f"Add {folder_name} (LoRA checkpoint)"

    print(f"\n⬆️ Uploading {folder_name} …")
    upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(folder_path),
        path_in_repo="",
        commit_message=commit_msg,
        delete_patterns=["*"],   # wipe previous contents so this commit reflects only this checkpoint
    )
    sha = last_commit_sha(REPO_ID, revision="main")

    # Tag only the “every Nth” checkpoints; if the latest happened to be every Nth, it’ll get a tag too.
    if iter_num % EVERY_N == 0:
        tag_name = f"{TAG_PREFIX}{iter_num}"
        print(f"🏷️  Tagging commit {sha[:7]} as {tag_name}")
        api.create_tag(
            repo_id=REPO_ID,
            tag=tag_name,
            revision=sha,
            tag_message=f"Checkpoint at iteration {iter_num}",
            repo_type="model",
        )

print("\n✅ Done.")
print(f"- Default branch `main` now points to: {selected[-1]} (latest)")
print(f"- Named revisions (tags) created for every {EVERY_N} iterations as `{TAG_PREFIX}<num>`.")
